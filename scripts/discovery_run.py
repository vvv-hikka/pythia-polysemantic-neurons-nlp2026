
import argparse
import json
import os
from pathlib import Path

import torch

from pythia_explorer.config import load_config
from pythia_explorer.model_loader import load_model
from pythia_explorer.activations import iter_mlp_activations
from pythia_explorer.data import (
    load_pile_validation,
    load_saved_dataset,
    save_dataset,
)
from pythia_explorer.discovery import StreamingActivationAccumulator


def save_checkpoint(path, accumulator, next_batch_idx):
    """Atomically save progress, so a partial write cannot corrupt a checkpoint."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    temp_path = path.with_suffix(".tmp")

    torch.save({
        "next_batch_idx": next_batch_idx,
        "accumulator": accumulator.state_dict(),
    }, temp_path)

    os.replace(temp_path, path)


def load_checkpoint(path, accumulator):
    checkpoint = torch.load(
        path,
        map_location="cpu",
        weights_only=False,
    )

    accumulator.load_state_dict(checkpoint["accumulator"])
    return checkpoint["next_batch_idx"]


def run_discovery(
    output_dir,
    n_texts=20_000,
    batch_size=32,
    max_length=256,
    top_k=20,
    checkpoint_every=25,
    seed=42,
    resume=True,
):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    dataset_path = output_dir / "dataset.jsonl"
    checkpoint_path = output_dir / "checkpoints" / "latest.pt"

    # --------------------------------------------------
    # 1. Dataset
    # --------------------------------------------------

    if resume and dataset_path.exists():
        print("Loading previously sampled dataset...")
        records = load_saved_dataset(dataset_path)
    else:
        print("Sampling The Pile validation split...")
        records = load_pile_validation(
            n_texts=n_texts,
            seed=seed,
        )
        save_dataset(records, dataset_path)

    texts = [record["text"] for record in records]

    dataset_info = {
        "dataset": "EleutherAI/pile_val_test",
        "split": "validation",
        "n_documents": len(records),
        "seed": seed,
        "sampling": "document-level reservoir sampling",
        "sources": {},
    }

    for record in records:
        source = record["source"]
        dataset_info["sources"][source] = (
            dataset_info["sources"].get(source, 0) + 1
        )

    with (output_dir / "dataset_info.json").open("w") as f:
        json.dump(dataset_info, f, indent=2)

    # --------------------------------------------------
    # 2. Model
    # --------------------------------------------------

    config = load_config()
    model, tokenizer = load_model(config.model)

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is not available.")

    model.eval()

    layers = list(range(model.config.num_hidden_layers))
    n_neurons = model.config.intermediate_size

    print(f"Layers: {layers}")
    print(f"Neurons per layer: {n_neurons}")
    print(f"Model dtype: {next(model.parameters()).dtype}")

    run_info = {
        "model": config.model.name,
        "checkpoint_step": config.model.checkpoint_step,
        "layers": layers,
        "n_neurons": n_neurons,
        "batch_size": batch_size,
        "max_length": max_length,
        "top_k": top_k,
        "seed": seed,
        "dataset": "EleutherAI/pile_val_test:validation",
    }

    run_info["n_documents"] = len(texts)

    run_config_path = output_dir / "run_config.json"

    if resume and checkpoint_path.exists() and run_config_path.exists():
        with run_config_path.open() as f:
            previous_config = json.load(f)

        if previous_config != run_info:
            raise ValueError(
                "Experiment configuration differs from the saved run. "
                "Use the original configuration or choose a new output directory."
            )

    with run_config_path.open("w") as f:
        json.dump(run_info, f, indent=2)

    with (output_dir / "run_config.json").open("w") as f:
        json.dump(run_info, f, indent=2)

    # --------------------------------------------------
    # 3. Accumulator and resume
    # --------------------------------------------------

    accumulator = StreamingActivationAccumulator(
        layers=layers,
        n_neurons=n_neurons,
        top_k=top_k,
    )

    start_batch_idx = 0

    if resume and checkpoint_path.exists():
        print("Restoring previous checkpoint...")
        start_batch_idx = load_checkpoint(
            checkpoint_path,
            accumulator,
        )

        print(f"Resuming from batch {start_batch_idx}")

    start_sequence_idx = start_batch_idx * batch_size
    remaining_texts = texts[start_sequence_idx:]

    if not remaining_texts:
        print("All batches have already been processed.")
        accumulator.save_results(output_dir)
        return accumulator

    # --------------------------------------------------
    # 4. Activation extraction
    # --------------------------------------------------

    batches = iter_mlp_activations(
        model=model,
        tokenizer=tokenizer,
        texts=remaining_texts,
        layers=layers,
        batch_size=batch_size,
        max_length=max_length,
        activation_types=("post",),
    )

    for local_batch_idx, batch in enumerate(batches):
        global_batch_idx = start_batch_idx + local_batch_idx

        batch_texts = batch["texts"]
        batch_size_actual = len(batch_texts)

        sequence_ids = torch.arange(
            start_sequence_idx + local_batch_idx * batch_size,
            start_sequence_idx + local_batch_idx * batch_size
                + batch_size_actual,
        )

        for layer in layers:
            activations = batch["activations"][layer]["post"]

            accumulator.update(
                layer=layer,
                activations=activations,
                attention_mask=batch["attention_mask"],
                sequence_ids=sequence_ids,
            )

        next_batch_idx = global_batch_idx + 1

        if next_batch_idx % checkpoint_every == 0:
            save_checkpoint(
                checkpoint_path,
                accumulator,
                next_batch_idx,
            )

        if next_batch_idx % 10 == 0:
            processed = min(
                next_batch_idx * batch_size,
                len(texts),
            )
            print(
                f"Processed {processed}/{len(texts)} documents "
                f"({100 * processed / len(texts):.1f}%)"
            )

    # --------------------------------------------------
    # 5. Final save
    # --------------------------------------------------

    save_checkpoint(
        checkpoint_path,
        accumulator,
        next_batch_idx,
    )

    accumulator.save_results(output_dir)

    print("Discovery run completed.")
    print("Results saved to:", output_dir)

    return accumulator


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--output-dir",
        default="artifacts/discovery",
    )
    parser.add_argument("--n-texts", type=int, default=20_000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--checkpoint-every", type=int, default=25)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-resume", action="store_true")

    args = parser.parse_args()

    run_discovery(
        output_dir=args.output_dir,
        n_texts=args.n_texts,
        batch_size=args.batch_size,
        max_length=args.max_length,
        top_k=args.top_k,
        checkpoint_every=args.checkpoint_every,
        seed=args.seed,
        resume=not args.no_resume,
    )
