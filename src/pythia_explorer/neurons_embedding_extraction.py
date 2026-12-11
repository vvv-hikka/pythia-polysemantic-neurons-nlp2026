"""
Extract neuron embeddings for the Pythia-160M polysemanticity analysis.

Implements the neuron-embedding equation from:
"From Tokens to Semantics: The Emergence and Stabilization of
Polysemanticity in Language Models"

For neuron k in layer l and token position t:
    e_k(x_t) = mlp_input_l(x_t) * W_l[k]

Here mlp_input_l is captured from the actual input to
gpt_neox.layers[l].mlp.dense_h_to_4h. This is the vector that is
multiplied by the neuron's incoming weight row in the Pythia MLP.
"""

from __future__ import annotations

import json
import warnings
from collections import defaultdict
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import torch


def _activation_dirs(discovery_dir: Path, activation_type: str):
    if activation_type not in {"pre", "post"}:
        raise ValueError("activation_type must be 'pre' or 'post'")
    prefix = "" if activation_type == "post" else "pre_"
    return (
        discovery_dir / f"{prefix}statistics",
        discovery_dir / f"{prefix}top_contexts",
    )


def _load_jsonl(path: Path) -> list[dict]:
    records = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))
    return records


def paper_neuron_sample(n_neurons: int = 3072, stride: int = 60) -> list[int]:
    """Paper-style systematic sample: every 60th neuron for Pythia-160M."""
    if stride <= 0:
        raise ValueError("stride must be positive")
    return list(range(0, n_neurons, stride))


def select_top_contexts(
    discovery_dir: str | Path,
    layers: Iterable[int],
    neurons_by_layer: dict[int, Iterable[int]] | None = None,
    activation_type: str = "post",
    threshold_fraction: float = 0.60,
    max_examples: int = 100,
    strict_top_k: bool = True,
) -> pd.DataFrame:
    """
    Select contexts whose activation exceeds threshold_fraction * neuron max.

    The discovery accumulator stores the top-K contexts, sorted by activation.
    Therefore top_k must be >= max_examples to reproduce the paper's up-to-100
    context selection. Use strict_top_k=False only for a small pilot.
    """
    discovery_dir = Path(discovery_dir)
    stats_dir, contexts_dir = _activation_dirs(discovery_dir, activation_type)

    run_config_path = discovery_dir / "run_config.json"
    if not run_config_path.exists():
        raise FileNotFoundError(f"Missing {run_config_path}")
    run_config = json.loads(run_config_path.read_text(encoding="utf-8"))

    stored_top_k = int(run_config.get("top_k", 0))
    if strict_top_k and stored_top_k < max_examples:
        raise ValueError(
            f"This discovery run saved top_k={stored_top_k}, but "
            f"max_examples={max_examples}. The paper's procedure needs up to "
            f"100 qualifying examples. Rerun discovery with top_k >= 100 "
            f"(preferably in a new output directory), or set strict_top_k=False "
            f"for a pilot using the available contexts."
        )

    selected = []
    for layer in layers:
        stats_path = stats_dir / f"layer_{layer:02d}.parquet"
        contexts_path = contexts_dir / f"layer_{layer:02d}.parquet"
        if not stats_path.exists() or not contexts_path.exists():
            raise FileNotFoundError(
                f"Missing discovery outputs for layer {layer}: "
                f"{stats_path} / {contexts_path}"
            )

        stats = pd.read_parquet(stats_path).set_index("neuron")
        contexts = pd.read_parquet(contexts_path)

        if neurons_by_layer is None:
            neuron_ids = paper_neuron_sample(
                n_neurons=int(run_config["n_neurons"]), stride=60
            )
        else:
            neuron_ids = list(neurons_by_layer.get(layer, []))

        for neuron in neuron_ids:
            if neuron not in stats.index:
                warnings.warn(f"Layer {layer}, neuron {neuron}: no stats row; skipping")
                continue

            neuron_max = float(stats.loc[neuron, "max"])
            threshold = threshold_fraction * neuron_max

            rows = contexts.loc[contexts["neuron"] == neuron].copy()
            rows = rows.loc[rows["activation"] >= threshold]
            rows = rows.sort_values("activation", ascending=False).head(max_examples)

            if rows.empty:
                warnings.warn(
                    f"Layer {layer}, neuron {neuron}: no stored contexts exceeded "
                    f"threshold {threshold:.5g}"
                )
                continue

            rows["layer"] = int(layer)
            rows["neuron"] = int(neuron)
            rows["neuron_max_activation"] = neuron_max
            rows["activation_threshold"] = threshold
            rows["activation_type"] = activation_type
            selected.append(rows)

    if not selected:
        raise ValueError("No contexts selected. Check layers, neurons and thresholds.")

    result = pd.concat(selected, ignore_index=True)
    result = result.drop_duplicates(
        ["layer", "neuron", "sequence_id", "token_position"]
    )
    return result


def _get_mlp_module(model, layer: int):
    # This project uses Hugging Face GPTNeoXForCausalLM / Pythia.
    try:
        return model.gpt_neox.layers[layer].mlp.dense_h_to_4h
    except AttributeError as exc:
        raise TypeError(
            "Expected a Hugging Face GPT-NeoX/Pythia model with "
            "model.gpt_neox.layers[layer].mlp.dense_h_to_4h"
        ) from exc


def extract_neuron_embeddings(
    model,
    tokenizer,
    discovery_dir: str | Path,
    output_dir: str | Path,
    layers: Iterable[int] | None = None,
    neurons_by_layer: dict[int, Iterable[int]] | None = None,
    activation_type: str = "post",
    threshold_fraction: float = 0.60,
    max_examples: int = 100,
    max_length: int = 256,
    batch_size: int = 16,
    context_window: int = 50,
    strict_top_k: bool = True,
) -> pd.DataFrame:
    """
    Each NPZ contains:
      embeddings: [n_examples, hidden_size], float32
      metadata_json: JSON string with activation, sequence_id, token_position,
                     rank, source, local context and original document text.

    The forward pre-hook captures the input to dense_h_to_4h. 
    """
    discovery_dir = Path(discovery_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    dataset_path = discovery_dir / "dataset" / "discovery_sample.jsonl"
    if not dataset_path.exists():
        raise FileNotFoundError(
            f"Missing frozen dataset: {dataset_path}. "
            "The sequence_id/token_position references must resolve to this sample."
        )

    run_config = json.loads(
        (discovery_dir / "run_config.json").read_text(encoding="utf-8")
    )
    if layers is None:
        layers = list(run_config["layers"])
    else:
        layers = list(layers)

    selected = select_top_contexts(
        discovery_dir=discovery_dir,
        layers=layers,
        neurons_by_layer=neurons_by_layer,
        activation_type=activation_type,
        threshold_fraction=threshold_fraction,
        max_examples=max_examples,
        strict_top_k=strict_top_k,
    )
    selected.to_parquet(output_dir / "selected_contexts.parquet", index=False)

    records = _load_jsonl(dataset_path)
    records_by_id = {int(r["sequence_id"]): r for r in records}

    # Build a fast lookup: layer -> sequence_id -> rows for that sequence.
    targets = defaultdict(lambda: defaultdict(list))
    for row in selected.to_dict("records"):
        sid = int(row["sequence_id"])
        if sid not in records_by_id:
            raise KeyError(f"sequence_id={sid} not found in {dataset_path}")
        targets[int(row["layer"])][sid].append(row)

    # Per-neuron output buffers.
    buffers = defaultdict(list)
    metadata = defaultdict(list)

    device = next(model.parameters()).device
    model.eval()

    # Cache incoming weight rows on CPU. W has shape [n_neurons, hidden_size].
    weight_rows = {}
    modules = {}
    captured_inputs = {}
    handles = []

    for layer in layers:
        module = _get_mlp_module(model, layer)
        modules[layer] = module
        weight_rows[layer] = module.weight.detach().float().cpu()

        def make_pre_hook(layer_idx):
            def pre_hook(_module, inputs):
                if not inputs:
                    raise RuntimeError(f"No input received by MLP dense layer {layer_idx}")
                # Keep the original dtype on CPU; cast only selected vectors to float32.
                captured_inputs[layer_idx] = inputs[0].detach().to("cpu")
            return pre_hook

        handles.append(module.register_forward_pre_hook(make_pre_hook(layer)))

    try:
        for start in range(0, len(records), batch_size):
            batch_records = records[start : start + batch_size]
            batch_texts = [r["text"] for r in batch_records]

            encoded = tokenizer(
                batch_texts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=max_length,
            )
            input_ids = encoded["input_ids"]
            attention_mask = encoded["attention_mask"]
            model_inputs = {
                key: value.to(device)
                for key, value in encoded.items()
            }

            captured_inputs.clear()
            with torch.inference_mode():
                model(**model_inputs)

            for layer in layers:
                if layer not in captured_inputs:
                    raise RuntimeError(f"MLP input hook did not fire for layer {layer}")

            for batch_idx, record in enumerate(batch_records):
                sid = int(record["sequence_id"])
                for layer in layers:
                    rows = targets[layer].get(sid, [])
                    if not rows:
                        continue

                    layer_inputs = captured_inputs[layer]
                    token_ids = input_ids[batch_idx].tolist()
                    valid_length = int(attention_mask[batch_idx].sum().item())

                    for row in rows:
                        pos = int(row["token_position"])
                        if pos < 0 or pos >= valid_length:
                            warnings.warn(
                                f"Invalid token position {pos} for sequence {sid}; skipping"
                            )
                            continue

                        neuron = int(row["neuron"])
                        h = layer_inputs[batch_idx, pos].float()
                        w = weight_rows[layer][neuron]
                        embedding = (h * w).numpy().astype(np.float32, copy=False)

                        left = max(0, pos - context_window)
                        right = min(valid_length, pos + context_window + 1)
                        context_ids = token_ids[left:right]
                        context_before = tokenizer.decode(
                            token_ids[left:pos],
                            clean_up_tokenization_spaces=False,
                        )

                        context_target = tokenizer.decode(
                            [token_ids[pos]],
                            clean_up_tokenization_spaces=False,
                        )

                        context_after = tokenizer.decode(
                            token_ids[pos + 1:right],
                            clean_up_tokenization_spaces=False,
                        )

                        key = (layer, neuron)
                        buffers[key].append(embedding)
                        metadata[key].append({
                            "layer": layer,
                            "neuron": neuron,
                            "rank": int(row["rank"]),
                            "activation": float(row["activation"]),
                            "sequence_id": sid,
                            "token_position": pos,
                            "source": record.get("source", ""),
                            "token_id": int(token_ids[pos]),
                            "token": tokenizer.decode(
                                [token_ids[pos]],
                                skip_special_tokens=False,
                                clean_up_tokenization_spaces=False,
                            ),
                            "context_before": context_before,
                            "context_target": context_target,
                            "context_after": context_after,
                            "document_text": record["text"],
                        })

            if (start // batch_size) % 50 == 0:
                print(f"Processed {min(start + batch_size, len(records))}/{len(records)} documents")

    finally:
        for handle in handles:
            handle.remove()

    summary_rows = []
    for (layer, neuron), vectors in sorted(buffers.items()):
        if not vectors:
            continue
        matrix = np.stack(vectors).astype(np.float32)
        meta = metadata[(layer, neuron)]

        filename = f"layer_{layer:02d}_neuron_{neuron:04d}.npz"
        np.savez_compressed(
            output_dir / filename,
            embeddings=matrix,
            metadata_json=np.asarray(json.dumps(meta, ensure_ascii=False)),
        )
        summary_rows.append({
            "layer": layer,
            "neuron": neuron,
            "n_examples": len(vectors),
            "embedding_dim": int(matrix.shape[1]),
            "file": filename,
        })

    summary = pd.DataFrame(summary_rows)
    summary.to_csv(output_dir / "extraction_summary.csv", index=False)

    manifest = {
        "model": run_config.get("model", "EleutherAI/pythia-160m"),
        "checkpoint_step": run_config.get("checkpoint_step", 143000),
        "activation_type_for_selection": activation_type,
        "threshold_fraction_of_max": threshold_fraction,
        "max_examples_per_neuron": max_examples,
        "max_length": max_length,
        "batch_size": batch_size,
        "embedding_definition": "input_to_mlp_dense_h_to_4h * dense_h_to_4h.weight[neuron]",
        "layers": layers,
        "n_neurons_with_embeddings": len(summary),
    }
    (output_dir / "extraction_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    return summary


if __name__ == "__main__":
    raise SystemExit(
        "Import extract_neuron_embeddings() from your notebook after loading "
        "the Pythia model and tokenizer. See IMPLEMENTATION_NOTES.md."
    )
