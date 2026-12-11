"""Screen context clusters at the final checkpoint and trace selected neurons."""
import argparse
import json
from pathlib import Path
from collections import defaultdict

import numpy as np
import pandas as pd
import torch
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import silhouette_score
from sentence_transformers import SentenceTransformer
from transformers import AutoModelForCausalLM, AutoTokenizer
import matplotlib.pyplot as plt

device = torch.device("cuda")

def cluster(x, threshold, minimum=3):
    x = np.asarray(x, dtype=np.float32)
    valid = np.linalg.norm(x, axis=1) > 1e-12
    labels = np.full(len(x), -1, dtype=int)
    if valid.sum() < minimum:
        return labels, 0, np.nan
    y = AgglomerativeClustering(n_clusters=None, metric='cosine', linkage='average',
                                distance_threshold=threshold).fit_predict(x[valid])
    for k in np.unique(y):
        if (y == k).sum() < minimum:
            y[y == k] = -1
    labels[valid] = y
    keep = labels >= 0
    count = len(set(labels[keep]))
    score = silhouette_score(x[keep], labels[keep], metric='cosine') if 1 < count < keep.sum() else np.nan
    return labels, count, score


def collect(model, tok, records, pairs, length, batch, top_k, device, fixed=None):
    by_layer = defaultdict(list)
    for l, n in pairs:
        by_layer[l].append(n)
    best = {p: [] for p in pairs}
    probes = defaultdict(dict)
    maxima = {p: -np.inf for p in pairs}
    captured = {}
    handles = []
    for l in by_layer:
        mlp = model.gpt_neox.layers[l].mlp
        def hook(mod, args, out, l=l):
            captured[l] = (args[0].detach(), mod.weight.detach(), out.detach())
        handles.append(mlp.dense_h_to_4h.register_forward_hook(hook))
    try:
        for start in range(0, len(records), batch):
            rows = records[start:start+batch]
            enc = tok([r['text'] for r in rows], padding=True, truncation=True,
                      max_length=length, return_tensors='pt').to(device)
            mask = enc.attention_mask.bool()
            ids = enc.input_ids.cpu().numpy()
            with torch.inference_mode():
                model.gpt_neox(**enc, use_cache=False)
                for l, neurons in by_layer.items():
                    h, w, pre = captured[l]
                    a = model.gpt_neox.layers[l].mlp.act(pre[..., neurons]).float()
                    for j, n in enumerate(neurons):
                        p = (l,n)
                        v = a[...,j].masked_fill(~mask, -torch.inf).flatten()
                        maxima[p] = max(maxima[p], float(v.max()))
                        vals, idx = v.topk(min(top_k, int(mask.sum())))
                        for val, i in zip(vals.cpu().tolist(), idx.cpu().tolist()):
                            b,t = divmod(i, ids.shape[1])
                            if val <= 0: continue
                            prefix = ids[b,max(0,t-48):t].tolist()
                            context = tok.decode(prefix, clean_up_tokenization_spaces=False)
                            token = tok.decode([int(ids[b,t])], clean_up_tokenization_spaces=False)
                            e = (h[b,t].float()*w[n].float()).cpu().numpy()
                            best[p].append((val, int(rows[b]['sequence_id']), t, token, context, e))
                        best[p] = sorted(best[p], key=lambda z: (-z[0],z[1],z[2]))[:top_k]
                        if fixed:
                            for b,r in enumerate(rows):
                                sid = int(r['sequence_id'])
                                for t in fixed.get(p, {}).get(sid, []):
                                    if t < mask.shape[1] and bool(mask[b,t]):
                                        probes[p][sid,t] = float(a[b,t,j])
    finally:
        for handle in handles: handle.remove()
    return best, maxima, probes


def assess(samples, maximum, encoder, args):
    samples = [r for r in samples if r[0] >= .6*maximum and r[4].strip()]
    # Avoid repeated identical left contexts for a given token.
    seen = set(); unique = []
    for r in samples:
        key = (r[3], r[4])
        if key not in seen:
            seen.add(key); unique.append(r)
    samples = unique
    if len(samples) < args.min_size:
        return samples, [-1]*len(samples), [-1]*len(samples), 'insufficient', 0, 0, np.nan
    e = np.stack([r[5] for r in samples])
    c = encoder.encode([r[4] for r in samples], normalize_embeddings=True, show_progress_bar=False)
    nl, nc, ns = cluster(e, args.neuron_threshold, args.min_size)
    cl, cc, cs = cluster(c, args.context_threshold, args.min_size)
    # Require multiple supported neuron clusters associated with distinct text clusters.
    mapping = {}
    for k in set(nl)-{-1}:
        values = cl[nl == k]; good = values[values >= 0]
        if len(good):
            ids, counts = np.unique(good, return_counts=True); i = counts.argmax()
            if counts[i] >= args.min_size and counts[i]/len(values) >= .7:
                mapping[k] = ids[i]
    if len(set(mapping.values())) >= 2 and ns >= .15 and cs >= .15:
        state = 'different_contexts'
    elif nc == cc == 1 and np.mean(nl>=0) >= .8 and np.mean(cl>=0) >= .8:
        state = 'similar_contexts'
    else:
        state = 'uncertain'
    return samples, nl, cl, state, nc, cc, ns


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--discovery-dir', required=True, type=Path)
    p.add_argument('--output', default='artifacts/context_history', type=Path)
    p.add_argument('--neurons', nargs='+', help='layer:neuron; default every 60th neuron')
    p.add_argument('--steps', nargs='+', type=int, default=[0,1,16,256,1000,*range(3000,143001,10000)])
    p.add_argument('--batch-size', type=int, default=8)
    p.add_argument('--top-k', type=int, default=100)
    p.add_argument('--min-size', type=int, default=3)
    p.add_argument('--neuron-threshold', type=float, default=.75)
    p.add_argument('--context-threshold', type=float, default=.45)
    p.add_argument('--limit-docs', type=int)
    args=p.parse_args();
    if min(args.batch_size,args.top_k,args.min_size) < 1: p.error('Positive sizes required')
    args.output.mkdir(parents=True,exist_ok=True)
    cfg=json.loads((args.discovery_dir/'run_config.json').read_text())
    with (args.discovery_dir / "dataset/discovery_sample.jsonl").open(
    	"r", encoding="utf-8"
    ) as f:
    	records = [json.loads(line) for line in f if line.strip()]
    if args.limit_docs: records=records[:args.limit_docs]
    if not records: raise ValueError('Empty frozen dataset')
    name=cfg.get('model','EleutherAI/pythia-160m')
    if not isinstance(name,str): raise ValueError('Expected model name in run_config')
    device='cuda' if torch.cuda.is_available() else 'cpu'
    encoder=SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2',device='cpu')
    final=143000; tok=AutoTokenizer.from_pretrained(name,revision=f'step{final}')
    tok.padding_side='right'; tok.pad_token=tok.eos_token
    model=AutoModelForCausalLM.from_pretrained(name,revision=f'step{final}').to(device).eval()
    pairs=[tuple(map(int,s.split(':'))) for s in args.neurons] if args.neurons else [(l,n) for l in cfg['layers'] for n in range(0,model.config.intermediate_size,60)]
    fixed={}; final_groups={}; summary=[]; examples=[]; probe_rows=[]
    for step in [final]+sorted(set(args.steps)-{final}):
        if step != final:
            if not pairs: break
            model=AutoModelForCausalLM.from_pretrained(name,revision=f'step{step}').to(device).eval()
        best,maxima,probes=collect(model,tok,records,pairs,int(cfg.get('max_length',256)),args.batch_size,args.top_k,device,fixed)
        selected=[]
        for pair in pairs:
            l,n=pair
            samples,nl,cl,state,nc,cc,score=assess(best[pair],maxima[pair],encoder,args)
            summary.append(dict(step=step,layer=l,neuron=n,state=state,neuron_clusters=nc,context_clusters=cc,n_examples=len(samples),silhouette=score,max_activation=maxima[pair]))
            for r,a,b in zip(samples,nl,cl):
                examples.append(dict(step=step,layer=l,neuron=n,activation=r[0],sequence_id=r[1],token_position=r[2],token=r[3],left_context=r[4],neuron_cluster=a,context_cluster=b))
            if step == final and state=='different_contexts':
                selected.append(pair); fixed[pair]=defaultdict(list); final_groups[pair]={}
                for r,a,b in zip(samples,nl,cl):
                    if a>=0 and b>=0:
                        fixed[pair][r[1]].append(r[2]); final_groups[pair][r[1],r[2]]=int(b)
                        probe_rows.append(dict(step=step,layer=l,neuron=n,final_context_cluster=int(b),sequence_id=r[1],token_position=r[2],activation=r[0],above_threshold=True))
            if step != final:
                for key,g in final_groups[pair].items():
                    value=probes[pair].get(key,np.nan)
                    probe_rows.append(dict(step=step,layer=l,neuron=n,final_context_cluster=g,sequence_id=key[0],token_position=key[1],activation=value,above_threshold=bool(maxima[pair]>0 and value>=.6*maxima[pair])))
        if step==final: pairs=selected
        del model
        if device=='cuda': torch.cuda.empty_cache()
        pd.DataFrame(summary).to_csv(args.output/'history.csv',index=False)
        pd.DataFrame(examples).to_csv(args.output/'contexts.csv',index=False)
        pd.DataFrame(probe_rows).to_csv(args.output/'fixed_contexts.csv',index=False)
        print(f'Completed step {step}: {len(pairs)} tracked neurons',flush=True)
    if probe_rows:
        rates=pd.DataFrame(probe_rows).groupby(['layer','neuron','step','final_context_cluster']).above_threshold.mean().reset_index()
        rates.to_csv(args.output/'context_retention.csv',index=False)
        for (l,n),g in rates.groupby(['layer','neuron']):
            fig,ax=plt.subplots()
            for c,h in g.groupby('final_context_cluster'):
                h=h.sort_values('step'); ax.plot(h.step,h.above_threshold,marker='.',label=f'Final context {c}')
            ax.set(xlabel='Training step',ylabel='Fraction above 0.6 × checkpoint max',ylim=(-.05,1.05)); ax.legend(); fig.savefig(args.output/f'layer_{l}_neuron_{n}.png'); plt.close(fig)

if __name__=='__main__': main()
