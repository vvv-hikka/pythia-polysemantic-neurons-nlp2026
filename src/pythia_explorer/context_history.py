"""Context-aware extension of the existing Pythia discovery pipeline."""
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import gc
import shutil
import numpy as np
import pandas as pd
import torch
from tqdm.auto import tqdm
from sklearn.metrics import silhouette_score
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer

from .config import ModelConfig
from .model_loader import load_model
from .data import load_saved_dataset
from .hooks import HookManager
from .discovery import StreamingActivationAccumulator
from .neurons_embedding_extraction import paper_neuron_sample, extract_neuron_embeddings
from .polysemanticity_clustering import cluster_one_neuron


def cluster_space(vectors, threshold, minimum=3):
    """Use repository clustering; keep raw baseline and size-filtered labels."""
    x = np.asarray(vectors, dtype=np.float32)
    raw = np.full(len(x), -1, dtype=int)
    valid = np.isfinite(x).all(axis=1) & (np.linalg.norm(x, axis=1) > 1e-12)
    if valid.any():
        raw[valid], _, _ = cluster_one_neuron(x[valid], distance_threshold=threshold)
    labels = raw.copy()
    for k in set(raw) - {-1}:
        if (raw == k).sum() < minimum:
            labels[raw == k] = -1
    keep = labels >= 0
    count = len(set(labels[keep]))
    score = silhouette_score(x[keep], labels[keep], metric='cosine') if 1 < count < keep.sum() else np.nan
    return raw, labels, count, float(score)


def assess(e, c, minimum=3, neuron_threshold=.75, context_threshold=.45):
    raw, nl, nc, ns = cluster_space(e, neuron_threshold, minimum)
    _, cl, cc, cs = cluster_space(c, context_threshold, minimum)
    mapping = {}
    for k in set(nl) - {-1}:
        values = cl[nl == k]
        good = values[values >= 0]
        if len(good):
            ids, counts = np.unique(good, return_counts=True)
            i = counts.argmax()
            if counts[i] >= minimum and counts[i] / len(values) >= .7:
                mapping[int(k)] = int(ids[i])
    if len(e) < minimum:
        state = 'insufficient'
    elif len(set(mapping.values())) >= 2 and ns >= .15 and cs >= .15:
        state = 'different_contexts'
    elif nc == cc == 1 and np.mean(nl >= 0) >= .8 and np.mean(cl >= 0) >= .8:
        state = 'similar_contexts'
    else:
        state = 'uncertain'
    metrics = dict(state=state, baseline_clusters=len(set(raw)-{-1}), baseline_multiple_clusters=len(set(raw)-{-1})>1, neuron_clusters=nc,
                   context_clusters=cc, n_examples=len(e), silhouette=ns, context_silhouette=cs,
                   neuron_noise=float(np.mean(nl < 0)) if len(e) else np.nan,
                   context_noise=float(np.mean(cl < 0)) if len(e) else np.nan,
                   matched_context_clusters=len(set(mapping.values())))
    return raw, nl, cl, metrics


def resolve_device(device):
    if device != 'auto':
        return device
    if torch.cuda.is_available():
        return 'cuda'
    if torch.backends.mps.is_available():
        return 'mps'
    return 'cpu'


def discover(model, tok, records, by_layer, length, batch, top_k, fixed):
    """Reuse streaming accumulator on compact neuron indices; probe fixed positions."""
    device = next(model.parameters()).device
    accum = {l: StreamingActivationAccumulator([l], len(ns), top_k) for l, ns in by_layer.items()}
    probes = {}
    with HookManager(model, to_cpu=False) as hooks:
        names = {l: f'gpt_neox.layers.{l}.mlp.dense_h_to_4h' for l in by_layer}
        for name in names.values():
            hooks.add_hook(name)
        for start in tqdm(range(0, len(records), batch), desc='Discover top activations'):
            rows = records[start:start+batch]
            sids = torch.tensor([r['sequence_id'] for r in rows])
            enc = tok([r['text'] for r in rows], padding=True, truncation=True,
                      max_length=length, return_tensors='pt').to(device)
            mask = enc.attention_mask.bool().cpu()
            hooks.reset()
            with torch.inference_mode():
                model.gpt_neox(**enc, use_cache=False)
                for l, ns in by_layer.items():
                    pre = hooks.activations[names[l]][..., ns]
                    a = model.gpt_neox.layers[l].mlp.act(pre).float().cpu()
                    accum[l].update(l, a, mask, sids)
                    for j, n in enumerate(ns):
                        positions = fixed.get((l,n), {})
                        if not positions:
                            continue
                        for b, sid in enumerate(sids.tolist()):
                            for t in positions.get(sid, []):
                                if 0 <= t < mask.shape[1] and mask[b,t]:
                                    probes[l,n,sid,t] = float(a[b,t,j])
    stats, tops = {}, {}
    for l, ns in by_layer.items():
        for dst, frame in [(stats, accum[l].statistics_dataframe(l)), (tops, accum[l].top_contexts_dataframe(l))]:
            frame['neuron'] = frame['neuron'].map(dict(enumerate(ns)))
            dst[l] = frame
    return stats, tops, probes


def stage_inputs(root, cfg, records, stats, tops, step, top_k):
    """Adapt in-memory discovery output to the existing extraction API.

    Keep original sequence IDs; only replay documents containing qualifying positions.
    Maxima still come from the full discovery corpus.
    """
    root = Path(root)
    for d in ['statistics','top_contexts','dataset']:
        (root/d).mkdir(parents=True, exist_ok=True)
    sids = set()
    for l, s in stats.items():
        s.to_parquet(root/'statistics'/f'layer_{l:02d}.parquet', index=False)
        t = tops[l].copy()
        t = t[t.activation > 0]
        t.to_parquet(root/'top_contexts'/f'layer_{l:02d}.parquet', index=False)
        # Keep every positive top-K position; let the repository apply its
        # own activation threshold exactly once.
        sids.update(t['sequence_id'].tolist())
    (root/'run_config.json').write_text(json.dumps({**cfg, 'checkpoint_step':step, 'top_k':top_k, 'layers':list(stats)}))
    missing = sids - {row['sequence_id'] for row in records}
    if missing:
        raise ValueError(f'Top-K sequence IDs absent from source dataset: {sorted(missing)[:10]}')
    with (root/'dataset'/'discovery_sample.jsonl').open('w', encoding='utf-8') as f:
        for row in records:
            if row['sequence_id'] in sids:
                f.write(json.dumps(row, ensure_ascii=False)+'\n')
    return bool(sids)


def run_context_history(discovery_dir, output_dir='artifacts/context_history_refactored', *,
                        neurons=None, steps=None, limit_docs=None, batch_size=8, top_k=100,
                        min_size=3, neuron_threshold=.75, context_threshold=.45,
                        device='auto', encoder_device='cpu', cache_dir=None,
                        reuse_final_discovery=False, save_embeddings=False, resume=False):
    """Run from a notebook; returns history, contexts, fixed contexts, retention.

    neurons: optional [(layer, neuron), ...]; otherwise every 60th neuron.
    reuse_final_discovery: use compatible existing final top-K/stats, not a rescan.
    """
    if min(batch_size, top_k, min_size) < 1:
        raise ValueError('Sizes must be positive')
    if limit_docs is not None and limit_docs < 1:
        raise ValueError('limit_docs must be positive')
    discovery_dir, out = Path(discovery_dir), Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((discovery_dir/'run_config.json').read_text())
    records = load_saved_dataset(discovery_dir/'dataset'/'discovery_sample.jsonl')
    if limit_docs is not None:
        records = records[:limit_docs]
    if not records:
        raise ValueError('Empty discovery dataset')
    if neurons is not None and not len(neurons):
        raise ValueError('neurons must be None or a nonempty list')
    final = 143000
    steps = [0,1,16,256,1000,*range(3000,143001,10000)] if steps is None else list(steps)
    name = cfg.get('model','EleutherAI/pythia-160m')
    if not isinstance(name,str):
        raise ValueError('Expected model name in discovery run_config.json')
    length = int(cfg.get('max_length',256))
    device = resolve_device(device)
    encoder = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2', device=encoder_device)
    print(f'Pythia: {device}; MiniLM: {encoder_device}; documents: {len(records)}', flush=True)
    summary, examples, probe_rows = [], [], []
    fixed, groups = {}, {}
    pairs = None if neurons is None else list(dict.fromkeys(tuple(x) for x in neurons))
    manifest = dict(model=name, final=final, steps=[final]+sorted(set(steps)-{final}),
                    n_documents=len(records), max_length=length, batch_size=batch_size, top_k=top_k,
                    min_size=min_size, neuron_threshold=neuron_threshold, context_threshold=context_threshold,
                    device=device, encoder_device=encoder_device, context_window=48,
                    activation_threshold=.6, alignment_threshold=.7, silhouette_threshold=.15,
                    reuse_final_discovery=reuse_final_discovery, discovery_dir=str(discovery_dir), neurons=pairs)
    completed = set()
    if resume:
        previous = json.loads((out/'run_config.json').read_text())
        # Compare all settings except hardware/cache-independent execution choices.
        for key in manifest:
            if key not in {'device', 'encoder_device', 'batch_size'} and previous.get(key) != json.loads(json.dumps(manifest[key])):
                raise ValueError(f'Resume configuration mismatch: {key}')
        history = pd.read_csv(out/'history.csv')
        contexts = pd.read_csv(out/'contexts.csv', keep_default_na=False)
        fixed_df = pd.read_csv(out/'fixed_contexts.csv')
        retention = pd.read_csv(out/'context_retention.csv')
        final_rows = history[history.step == final]
        if final_rows.empty:
            raise ValueError('Resume requires completed final checkpoint')
        pairs = [(int(r.layer), int(r.neuron)) for r in final_rows.itertuples() if r.state == 'different_contexts']
        completed = set(history.step.astype(int))
        if not completed <= set(manifest['steps']):
            raise ValueError('Unexpected saved checkpoints')
        if history.duplicated(['step','layer','neuron']).any():
            raise ValueError('Duplicate saved neuron rows')
        for step in completed - {final}:
            rows = history[history.step == step]
            if set(zip(rows.layer, rows.neuron)) != set(pairs):
                raise ValueError(f'Incomplete checkpoint {step}; inspect saved CSVs')
        for l,n in pairs:
            fixed[l,n] = defaultdict(list)
            groups[l,n] = {}
        for r in fixed_df[fixed_df.step == final].itertuples():
            pair = (int(r.layer), int(r.neuron))
            sid,t = int(r.sequence_id),int(r.token_position)
            fixed[pair][sid].append(t)
            groups[pair][sid,t] = int(r.final_context_cluster)
        if any(not groups[p] for p in pairs):
            raise ValueError('Missing fixed final contexts')
        for step in completed:
            expected = {(l,n,sid,t) for (l,n), g in groups.items() for sid,t in g}
            rows = fixed_df[fixed_df.step == step]
            if set(zip(rows.layer,rows.neuron,rows.sequence_id,rows.token_position)) != expected or len(rows) != len(expected):
                raise ValueError(f'Incomplete fixed contexts at checkpoint {step}')
        if not set(contexts.step.astype(int)) <= completed:
            raise ValueError('Saved contexts contain uncommitted checkpoint')
        summary = history.to_dict('records')
        examples = contexts.to_dict('records')
        probe_rows = fixed_df.to_dict('records')
        tok = AutoTokenizer.from_pretrained(name, revision=f'step{final}', cache_dir=cache_dir)
        tok.padding_side = 'right'
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        print(f'Resuming; completed checkpoints: {sorted(completed)}; tracked neurons: {len(pairs)}', flush=True)
    else:
        (out/'run_config.json').write_text(json.dumps(manifest,indent=2))
    for step in manifest['steps']:
        if step in completed:
            continue
        if pairs == []:
            break
        model, checkpoint_tok = load_model(ModelConfig(name=name, checkpoint_step=step, device=device, cache_dir=cache_dir))
        if step == final:
            tok = checkpoint_tok
            tok.padding_side = 'right'
        # Use the same tokenizer at every checkpoint for fixed positions.
        if pairs is None:
            pairs = [(l,n) for l in cfg['layers'] for n in paper_neuron_sample(model.config.intermediate_size)]
        by_layer = defaultdict(list)
        for l,n in pairs:
            if not (0 <= l < model.config.num_hidden_layers and 0 <= n < model.config.intermediate_size):
                raise ValueError(f'Invalid neuron {(l,n)}')
            by_layer[l].append(n)
        print(f'Step {step}: {len(pairs)} neurons', flush=True)
        if step == final and reuse_final_discovery:
            if limit_docs is not None or cfg.get('checkpoint_step') != final or int(cfg.get('top_k',0)) < top_k:
                raise ValueError('Reuse requires full dataset, checkpoint 143000 and stored top_k >= requested top_k')
            stats, tops, probes = {}, {}, {}
            for l, ns in by_layer.items():
                s = pd.read_parquet(discovery_dir/'statistics'/f'layer_{l:02d}.parquet')
                t = pd.read_parquet(discovery_dir/'top_contexts'/f'layer_{l:02d}.parquet')
                stats[l] = s[s.neuron.isin(ns)]
                if set(stats[l].neuron) != set(ns):
                    raise ValueError(f'Cached discovery lacks selected neurons in layer {l}')
                tops[l] = t[t.neuron.isin(ns)].sort_values('rank').groupby('neuron').head(top_k)
        else:
            stats, tops, probes = discover(model,tok,records,by_layer,length,batch_size,top_k,fixed)
        maxima = {(l,int(r.neuron)):float(r['max']) for l,s in stats.items() for _,r in s.iterrows()}
        selected = []
        with TemporaryDirectory() as temp:
            root = Path(temp)/'discovery'
            emb_dir = Path(temp)/'embeddings'
            if stage_inputs(root,cfg,records,stats,tops,step,top_k):
                print('Extracting embeddings with repository implementation', flush=True)
                extract_neuron_embeddings(model,tok,root,emb_dir,layers=list(by_layer),neurons_by_layer=by_layer,
                                          max_examples=top_k,max_length=length,batch_size=batch_size,context_window=48)
            if save_embeddings and emb_dir.exists():
                dest = out/f'embeddings_step{step}'
                if dest.exists():
                    shutil.rmtree(dest)
                shutil.copytree(emb_dir, dest)
            record_by_id = {r['sequence_id']:r for r in records}
            for l,n in tqdm(pairs,desc='Compare clusters'):
                path = emb_dir/f'layer_{l:02d}_neuron_{n:04d}.npz'
                meta, vectors = [], []
                if path.exists():
                    with np.load(path,allow_pickle=False) as z:
                        metadata = json.loads(z['metadata_json'].item())
                        seen = set()
                        for r,e in zip(metadata,z['embeddings']):
                            # Works with both the original and updated repository metadata schema.
                            context = r.get('context_before')
                            if context is None:
                                ids = tok(record_by_id[r['sequence_id']]['text'],truncation=True,max_length=length)['input_ids']
                                t = r['token_position']
                                context = tok.decode(ids[max(0,t-48):t],clean_up_tokenization_spaces=False)
                            key = (r['token'],context)
                            if not context.strip() or key in seen or r['activation'] <= 0:
                                continue
                            seen.add(key)
                            meta.append({**r,'left_context':context})
                            vectors.append(e)
                e = np.asarray(vectors,dtype=np.float32).reshape(-1,model.config.hidden_size)
                c = encoder.encode([r['left_context'] for r in meta],normalize_embeddings=True,show_progress_bar=False) if meta else np.empty((0,384),dtype=np.float32)
                raw,nl,cl,m = assess(e,c,min_size,neuron_threshold,context_threshold)
                summary.append(dict(step=step,layer=l,neuron=n,max_activation=maxima[l,n],**m))
                for r,a,b,z in zip(meta,nl,cl,raw):
                    examples.append(dict(step=step,layer=l,neuron=n,activation=r['activation'],sequence_id=r['sequence_id'],token_position=r['token_position'],token=r['token'],left_context=r['left_context'],baseline_cluster=z,neuron_cluster=a,context_cluster=b))
                if step == final and m['state']=='different_contexts':
                    selected.append((l,n))
                    fixed[l,n] = defaultdict(list)
                    groups[l,n] = {}
                    for r,a,b in zip(meta,nl,cl):
                        if a >= 0 and b >= 0:
                            sid,t = r['sequence_id'],r['token_position']
                            fixed[l,n][sid].append(t)
                            groups[l,n][sid,t] = int(b)
                            probe_rows.append(dict(step=step,layer=l,neuron=n,final_context_cluster=b,sequence_id=sid,token_position=t,activation=r['activation'],above_threshold=True))
                if step != final:
                    for (sid,t),g in groups[l,n].items():
                        value = probes.get((l,n,sid,t),np.nan)
                        above = bool(maxima[l,n]>0 and value>=.6*maxima[l,n]) if np.isfinite(value) else np.nan
                        probe_rows.append(dict(step=step,layer=l,neuron=n,final_context_cluster=g,sequence_id=sid,token_position=t,activation=value,above_threshold=above))
        if step == final:
            pairs = selected
        del model
        gc.collect()
        if device == 'cuda':
            torch.cuda.empty_cache()
        history = pd.DataFrame(summary)
        contexts = pd.DataFrame(examples,columns=['step','layer','neuron','activation','sequence_id','token_position','token','left_context','baseline_cluster','neuron_cluster','context_cluster'])
        fixed_df = pd.DataFrame(probe_rows,columns=['step','layer','neuron','final_context_cluster','sequence_id','token_position','activation','above_threshold'])
        fixed_df['above_threshold'] = pd.to_numeric(fixed_df['above_threshold'], errors='coerce')
        retention = fixed_df.groupby(['layer','neuron','step','final_context_cluster']).above_threshold.agg(['mean','count','size']).reset_index().rename(columns={'mean':'above_threshold','count':'n_valid','size':'n_probes'}) if len(fixed_df) else pd.DataFrame(columns=['layer','neuron','step','final_context_cluster','above_threshold','n_valid','n_probes'])
        for filename,frame in [('history',history),('contexts',contexts),('fixed_contexts',fixed_df),('context_retention',retention)]:
            frame.to_csv(out/f'{filename}.csv',index=False)
        print(f'Completed step {step}: {len(pairs)} tracked neurons',flush=True)
    return history, contexts, fixed_df, retention
