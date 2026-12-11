"""
Visualizations for neuron-embedding clustering results.

Creates:
  - cosine-distance heatmap ordered by cluster
  - hierarchical dendrogram
  - 2D metric-MDS plot from the precomputed cosine distances
  - cluster-count comparison across neurons
  - readable per-cluster context files
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import dendrogram
from sklearn.manifold import MDS
import seaborn as sns


def _load_neuron_data(embeddings_dir: Path, clustering_dir: Path, layer: int, neuron: int):
    stem = f"layer_{layer:02d}_neuron_{neuron:04d}"
    emb_path = embeddings_dir / f"{stem}.npz"
    dist_path = clustering_dir / f"{stem}_distances.npy"
    contexts_path = clustering_dir / "clustered_contexts.parquet"
    linkage_path = clustering_dir / f"{stem}_linkage.npy"

    data = np.load(emb_path, allow_pickle=False)
    metadata = json.loads(str(data["metadata_json"].item()))
    distances = np.load(dist_path)
    all_contexts = pd.read_parquet(contexts_path)
    contexts = all_contexts.loc[
        (all_contexts["layer"] == layer) &
        (all_contexts["neuron"] == neuron)
    ].copy()

    tree = np.load(linkage_path) if linkage_path.exists() else None
    if len(contexts) != len(metadata):
        raise ValueError(
            f"Context/embedding count mismatch for layer {layer}, neuron {neuron}"
        )
    contexts = contexts.sort_values("rank").reset_index(drop=True)
    return data["embeddings"], metadata, distances, contexts, tree


def plot_neuron_analysis(
    embeddings_dir: str | Path,
    clustering_dir: str | Path,
    output_dir: str | Path,
    layer: int,
    neuron: int,
    show: bool = True,
):
    embeddings_dir = Path(embeddings_dir)
    clustering_dir = Path(clustering_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    embeddings, metadata, distances, contexts, tree = _load_neuron_data(
        embeddings_dir, clustering_dir, layer, neuron
    )
    labels = contexts["cluster"].to_numpy()
    order = np.argsort(labels, kind="stable")
    ordered_distances = distances[np.ix_(order, order)]

    # 1. Distance heatmap, grouped by cluster.
    fig, ax = plt.subplots(figsize=(8, 7))
    image = ax.imshow(ordered_distances, aspect="auto", interpolation="nearest")
    ax.set_title(f"Layer {layer}, neuron {neuron}: cosine-distance matrix")
    ax.set_xlabel("Contexts (ordered by cluster)")
    ax.set_ylabel("Contexts (ordered by cluster)")
    fig.colorbar(image, ax=ax, label="Cosine distance")
    fig.tight_layout()
    fig.savefig(output_dir / f"{Path(f'layer_{layer:02d}_neuron_{neuron:04d}')}_heatmap.png", dpi=180)
    if show:
        plt.show()
    plt.close(fig)

    # 2. Dendrogram.
    if tree is not None:
        fig, ax = plt.subplots(figsize=(10, 4))
        threshold = float(contexts["distance_threshold"].iloc[0])

        dendrogram(
            tree,
            ax=ax,
            no_labels=True,
            color_threshold=threshold,
        )

        ax.axhline(
            threshold,
            linestyle="--",
            linewidth=1,
            label=f"distance threshold = {threshold:.2f}",
        )
        ax.set_title(f"Layer {layer}, neuron {neuron}: hierarchical clustering")
        ax.set_ylabel("Cosine distance")
        ax.legend()
        fig.tight_layout()
        fig.savefig(output_dir / f"layer_{layer:02d}_neuron_{neuron:04d}_dendrogram.png", dpi=180)
        if show:
            plt.show()
        plt.close(fig)

    # 3. 2D metric MDS from the precomputed cosine-distance matrix.
    if len(embeddings) >= 2:
        try:
            reducer = MDS(
                n_components=2,
                dissimilarity="precomputed",
                random_state=42,
                normalized_stress="auto",
            )
        except TypeError:  # compatibility with older scikit-learn versions
            reducer = MDS(
                n_components=2,
                dissimilarity="precomputed",
                random_state=42,
            )
        coords = reducer.fit_transform(distances)
        fig, ax = plt.subplots(figsize=(7, 6))
        scatter = ax.scatter(
            coords[:, 0], coords[:, 1],
            c=labels, cmap="tab20", s=45, alpha=0.85,
        )
        ax.set_title(f"Layer {layer}, neuron {neuron}: metric-MDS")
        ax.set_xlabel("MDS dimension 1")
        ax.set_ylabel("MDS dimension 2")
        fig.colorbar(scatter, ax=ax, label="Cluster")
        fig.tight_layout()
        fig.savefig(output_dir / f"layer_{layer:02d}_neuron_{neuron:04d}_mds.png", dpi=180)
        if show:
            plt.show()
        plt.close(fig)

    # 4. Human-readable cluster examples.
    text_path = output_dir / f"layer_{layer:02d}_neuron_{neuron:04d}_clusters.txt"
    with text_path.open("w", encoding="utf-8") as f:
        f.write(f"Layer {layer}, neuron {neuron}\n")
        f.write(f"Number of clusters: {contexts['cluster'].nunique()}\n\n")
        for cluster_id, group in contexts.groupby("cluster", sort=True):
            f.write(f"\n{'=' * 80}\nCLUSTER {cluster_id} (n={len(group)})\n{'=' * 80}\n")
            for _, row in group.sort_values("rank").iterrows():
                f.write(
                    f"\nrank={row['rank']} activation={row['activation']:.6g} "
                    f"sequence_id={row['sequence_id']} position={row['token_position']} "
                    f"source={row.get('source', '')}\n"
                )
                context = (
                    f"{row['context_before']}"
                    f" **{row['context_target']}** "
                    f"{row['context_after']}"
                )
                f.write(context.replace("\n", " ") + "\n")

    return {
        "heatmap": output_dir / f"layer_{layer:02d}_neuron_{neuron:04d}_heatmap.png",
        "dendrogram": output_dir / f"layer_{layer:02d}_neuron_{neuron:04d}_dendrogram.png",
        "mds": output_dir / f"layer_{layer:02d}_neuron_{neuron:04d}_mds.png",
        "contexts": text_path,
    }


def plot_cluster_count_comparison(
    clustering_dir: str | Path,
    output_path: str | Path | None = None,
    show: bool = True,
):
    """
    Create three readable visualizations:
    1. Cluster-count distribution across layers.
    2. Neuron-by-layer heatmap.
    3. Top neurons ranked by cluster count.
    """
    clustering_dir = Path(clustering_dir)
    summary = pd.read_csv(
        clustering_dir / "cluster_summary.csv"
    )

    required = {"layer", "neuron", "cluster_count"}
    missing = required - set(summary.columns)

    if missing:
        raise ValueError(f"Missing columns in cluster summary: {missing}")

    summary = summary.sort_values(["layer", "neuron"])

    # --------------------------------------------------
    # 1. Distribution across layers
    # --------------------------------------------------
    fig, ax = plt.subplots(figsize=(11, 5))

    sns.boxplot(
        data=summary,
        x="layer",
        y="cluster_count",
        ax=ax,
        showfliers=False,
    )

    sns.stripplot(
        data=summary,
        x="layer",
        y="cluster_count",
        ax=ax,
        color="black",
        alpha=0.35,
        size=3,
        jitter=0.2,
    )

    ax.set_title("Distribution of cluster counts across layers")
    ax.set_xlabel("Layer")
    ax.set_ylabel("Number of clusters")
    ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()

    if output_path is None:
        output_path = clustering_dir / "cluster_count_comparison.png"

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig.savefig(output_path, dpi=220, bbox_inches="tight")

    if show:
        plt.show()

    plt.close(fig)

    # --------------------------------------------------
    # 2. Neuron x layer heatmap
    # --------------------------------------------------
    pivot = summary.pivot_table(
        index="neuron",
        columns="layer",
        values="cluster_count",
        aggfunc="first",
    )

    fig, ax = plt.subplots(
        figsize=(12, max(7, len(pivot) * 0.035))
    )

    sns.heatmap(
        pivot,
        cmap="viridis",
        linewidths=0,
        cbar_kws={"label": "Number of clusters"},
        ax=ax,
    )

    ax.set_title("Neuron-embedding cluster counts")
    ax.set_xlabel("Layer")
    ax.set_ylabel("Neuron index")

    fig.tight_layout()

    heatmap_path = (
        clustering_dir / "neuron_layer_cluster_heatmap.png"
    )
    fig.savefig(heatmap_path, dpi=220, bbox_inches="tight")

    if show:
        plt.show()

    plt.close(fig)

    # --------------------------------------------------
    # 3. Top neurons
    # --------------------------------------------------
    top = summary.sort_values(
        ["cluster_count", "layer", "neuron"],
        ascending=[False, True, True],
    ).head(30).copy()

    top["label"] = top.apply(
        lambda row: f"L{int(row.layer)} / N{int(row.neuron)}",
        axis=1,
    )

    top = top.sort_values("cluster_count")

    fig, ax = plt.subplots(figsize=(10, 9))

    ax.barh(
        top["label"],
        top["cluster_count"],
    )

    ax.set_title("Top 30 neurons by cluster count")
    ax.set_xlabel("Number of clusters")
    ax.set_ylabel("Layer / neuron")
    ax.grid(axis="x", alpha=0.25)

    fig.tight_layout()

    top_path = clustering_dir / "top_clustered_neurons.png"
    fig.savefig(top_path, dpi=220, bbox_inches="tight")

    if show:
        plt.show()

    plt.close(fig)

    return summary


if __name__ == "__main__":
    raise SystemExit(
        "Import plot_neuron_analysis() and plot_cluster_count_comparison() "
        "from your notebook. See IMPLEMENTATION_NOTES.md."
    )
