"""
Cluster neuron embeddings using cosine distance and hierarchical clustering.

The primary output is cluster_count per neuron. Treat it as a proxy for
polysemanticity, not as ground-truth semantic labels.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from sklearn.metrics.pairwise import cosine_distances


def cluster_one_neuron(
    embeddings: np.ndarray,
    distance_threshold: float = 0.75,
    linkage_method: str = "average",
):
    """Return labels, square cosine-distance matrix and linkage matrix."""
    embeddings = np.asarray(embeddings, dtype=np.float32)

    if embeddings.ndim != 2:
        raise ValueError("embeddings must have shape [n_examples, embedding_dim]")
    if len(embeddings) == 0:
        raise ValueError("Cannot cluster an empty embedding matrix")

    # Cosine distance is undefined for zero vectors. These should be rare;
    # reject them rather than silently produce misleading distances.
    norms = np.linalg.norm(embeddings, axis=1)
    if np.any(norms < 1e-12):
        bad = np.where(norms < 1e-12)[0].tolist()
        raise ValueError(f"Zero-norm neuron embeddings at row indices {bad}")

    distances = cosine_distances(embeddings)
    distances = np.clip(distances, 0.0, 2.0)
    np.fill_diagonal(distances, 0.0)

    n = len(embeddings)
    if n == 1:
        return np.array([1], dtype=int), distances, None
    if n == 2:
        labels = np.ones(2, dtype=int) if distances[0, 1] <= distance_threshold else np.array([1, 2])
        return labels, distances, None

    condensed = squareform(distances, checks=False)
    tree = linkage(condensed, method=linkage_method)
    labels = fcluster(
        tree,
        t=distance_threshold,
        criterion="distance",
    )
    return labels.astype(int), distances, tree


def cluster_embedding_directory(
    embeddings_dir: str | Path,
    output_dir: str | Path,
    distance_threshold: float = 0.75,
    linkage_method: str = "average",
) -> pd.DataFrame:
    embeddings_dir = Path(embeddings_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    summary_rows = []
    all_context_rows = []

    files = sorted(embeddings_dir.glob("layer_*_neuron_*.npz"))
    if not files:
        raise FileNotFoundError(f"No neuron embedding NPZ files found in {embeddings_dir}")

    for path in files:
        data = np.load(path, allow_pickle=False)
        embeddings = data["embeddings"]
        metadata = json.loads(str(data["metadata_json"].item()))

        labels, distances, tree = cluster_one_neuron(
            embeddings,
            distance_threshold=distance_threshold,
            linkage_method=linkage_method,
        )

        layer = int(metadata[0]["layer"])
        neuron = int(metadata[0]["neuron"])

        for item, label in zip(metadata, labels):
            row = dict(item)
            row["cluster"] = int(label)
            row["distance_threshold"] = float(distance_threshold)
            all_context_rows.append(row)

        np.save(
            output_dir / f"layer_{layer:02d}_neuron_{neuron:04d}_distances.npy",
            distances,
        )
        if tree is not None:
            np.save(
                output_dir / f"layer_{layer:02d}_neuron_{neuron:04d}_linkage.npy",
                tree,
            )

        upper = distances[np.triu_indices(len(distances), k=1)]
        summary_rows.append({
            "layer": layer,
            "neuron": neuron,
            "n_examples": len(metadata),
            "cluster_count": int(len(np.unique(labels))),
            "mean_pairwise_cosine_distance": float(upper.mean()) if len(upper) else 0.0,
            "median_pairwise_cosine_distance": float(np.median(upper)) if len(upper) else 0.0,
            "distance_threshold": float(distance_threshold),
            "linkage_method": linkage_method,
            "embedding_file": path.name,
        })

    summary = pd.DataFrame(summary_rows).sort_values(
        ["layer", "cluster_count", "neuron"],
        ascending=[True, False, True],
    )
    contexts = pd.DataFrame(all_context_rows)

    summary.to_csv(output_dir / "cluster_summary.csv", index=False)
    contexts.to_parquet(output_dir / "clustered_contexts.parquet", index=False)

    config = {
        "distance": "cosine distance = 1 - cosine similarity",
        "distance_threshold": distance_threshold,
        "linkage_method": linkage_method,
        "cluster_count_interpretation": (
            "Proxy for polysemanticity; inspect context clusters before interpreting."
        ),
    }
    (output_dir / "clustering_config.json").write_text(
        json.dumps(config, indent=2), encoding="utf-8"
    )
    return summary


if __name__ == "__main__":
    raise SystemExit(
        "Import cluster_embedding_directory() from your notebook. "
        "See IMPLEMENTATION_NOTES.md."
    )
