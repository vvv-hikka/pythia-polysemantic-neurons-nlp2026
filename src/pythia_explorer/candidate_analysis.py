from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, Literal

import numpy as np
import pandas as pd


def activation_output_paths(output_dir: Path | str, activation_type: str) -> tuple[Path, Path]:
    if activation_type not in {"pre", "post"}:
        raise ValueError("activation_type must be 'pre' or 'post'")

    output_dir = Path(output_dir)
    prefix = "" if activation_type == "post" else "pre_"
    return (
        output_dir / f"{prefix}statistics",
        output_dir / f"{prefix}top_contexts",
    )


def load_discovery_outputs(
    output_dir: Path | str,
    activation_type: str = "post",
    layers: Iterable[int] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Load discovery statistics and top contexts from one run."""
    stats_dir, contexts_dir = activation_output_paths(output_dir, activation_type)
    if not stats_dir.is_dir() or not contexts_dir.is_dir():
        raise FileNotFoundError(
            f"Missing {activation_type} output directories: "
            f"{stats_dir} and {contexts_dir}"
        )

    selected_layers = set(layers) if layers is not None else None
    stats_frames = []
    context_frames = []

    for path in sorted(stats_dir.glob("layer_*.parquet")):
        layer = int(path.stem.removeprefix("layer_"))
        if selected_layers is None or layer in selected_layers:
            frame = pd.read_parquet(path)
            frame["layer"] = layer
            stats_frames.append(frame)

    for path in sorted(contexts_dir.glob("layer_*.parquet")):
        layer = int(path.stem.removeprefix("layer_"))
        if selected_layers is None or layer in selected_layers:
            frame = pd.read_parquet(path)
            frame["layer"] = layer
            context_frames.append(frame)

    if not stats_frames:
        raise ValueError("No matching statistics parquet files found")

    stats = pd.concat(stats_frames, ignore_index=True)
    contexts = (
        pd.concat(context_frames, ignore_index=True)
        if context_frames
        else pd.DataFrame(columns=["neuron", "rank", "activation", "sequence_id", "token_position", "layer"])
    )

    output_dir = Path(output_dir)
    run_config = {}
    run_config_path = output_dir / "run_config.json"
    if run_config_path.exists():
        with run_config_path.open("r", encoding="utf-8") as f:
            run_config = json.load(f)

    stats["activation_type"] = activation_type
    contexts["activation_type"] = activation_type
    return stats, contexts, run_config


def load_saved_texts(output_dir: Path | str) -> dict[int, dict]:
    """Map discovery sequence IDs to saved dataset records."""
    dataset_path = Path(output_dir) / "dataset" / "discovery_sample.jsonl"
    if not dataset_path.exists():
        return {}

    records = {}
    with dataset_path.open("r", encoding="utf-8") as f:
        for line in f:
            record = json.loads(line)
            records[int(record["sequence_id"])] = record
    return records


def enrich_contexts(
    contexts: pd.DataFrame,
    output_dir: Path | str,
) -> pd.DataFrame:
    texts = load_saved_texts(output_dir)
    if not texts:
        return contexts.copy()

    enriched = contexts.copy()
    enriched["text"] = enriched["sequence_id"].map(
        lambda sequence_id: texts.get(int(sequence_id), {}).get("text", "")
    )
    enriched["source"] = enriched["sequence_id"].map(
        lambda sequence_id: texts.get(int(sequence_id), {}).get("source", "unknown")
    )
    return enriched


def rank_neurons(
    stats: pd.DataFrame,
    contexts: pd.DataFrame,
    *,
    rank_as: Literal["polysemantic", "monosemantic"] = "polysemantic",
    diversity_weight: float = 0.45,
    spread_weight: float = 0.35,
    strength_weight: float = 0.20,
) -> pd.DataFrame:
    """
    Rank neurons with explicit, configurable screen metrics.

    This is candidate screening, not a semantic interpretation of neurons.
    """
    if not stats.empty:
        frame = stats.copy()
    else:
        return pd.DataFrame()

    required = {"neuron", "layer", "mean", "std", "max"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Missing statistics columns: {sorted(missing)}")

    if contexts.empty:
        context_metrics = pd.DataFrame(
            columns=[
                "neuron", "layer", "top_context_count",
                "unique_sequence_count", "context_diversity",
                "repeated_sequence_fraction",
            ]
        )
    else:
        context_metrics = (
            contexts.groupby(["layer", "neuron"], as_index=False)
            .agg(
                top_context_count=("activation", "size"),
                unique_sequence_count=("sequence_id", "nunique"),
                max_top_activation=("activation", "max"),
            )
        )
        context_metrics["context_diversity"] = (
            context_metrics["unique_sequence_count"]
            / context_metrics["top_context_count"].clip(lower=1)
        )
        context_metrics["repeated_sequence_fraction"] = (
            1.0 - context_metrics["context_diversity"]
        )

    frame = frame.merge(
        context_metrics,
        on=["layer", "neuron"],
        how="left",
    )
    for column in (
        "top_context_count",
        "unique_sequence_count",
        "context_diversity",
        "repeated_sequence_fraction",
    ):
        frame[column] = pd.to_numeric(frame[column], errors="coerce").fillna(0)

    mean_abs = frame["mean"].abs() + frame["std"].abs() + 1e-8
    frame["relative_spread"] = (
        frame["std"].abs() / mean_abs
    ).clip(upper=2.0)

    for source, target in (
        ("max", "strength_rank"),
        ("relative_spread", "spread_rank"),
        ("context_diversity", "diversity_rank"),
    ):
        frame[target] = frame[source].rank(pct=True, method="average")

    frame["polysemantic_score"] = (
        diversity_weight * frame["diversity_rank"]
        + spread_weight * frame["spread_rank"]
        + strength_weight * frame["strength_rank"]
    )
    frame["monosemantic_score"] = (
        0.50 * frame["strength_rank"]
        + 0.35 * (1.0 - frame["diversity_rank"])
        + 0.15 * frame["spread_rank"]
    )

    frame["warning"] = np.where(
        frame["top_context_count"] < 5,
        "too_few_top_contexts",
        np.where(
            frame["context_diversity"] < 0.50,
            "top_contexts_repetitive",
            "",
        ),
    )

    score_column = (
        "polysemantic_score"
        if rank_as == "polysemantic"
        else "monosemantic_score"
    )
    frame = frame.sort_values(
        ["layer", score_column, "max"],
        ascending=[True, False, False],
    )
    frame.insert(0, "rank", frame.groupby("layer").cumcount() + 1)
    return frame


def shortlist_neurons(
    stats: pd.DataFrame,
    contexts: pd.DataFrame,
    *,
    rank_as: Literal["polysemantic", "monosemantic"] = "polysemantic",
    top_n: int = 20,
    layers: Iterable[int] | None = None,
    activation_type: str | None = None,
) -> pd.DataFrame:
    frame = rank_neurons(stats, contexts, rank_as=rank_as)
    if layers is not None:
        frame = frame[frame["layer"].isin(set(layers))]
    if activation_type is not None:
        frame = frame[frame["activation_type"] == activation_type]
    return frame.groupby("layer", sort=False).head(top_n).reset_index(drop=True)
