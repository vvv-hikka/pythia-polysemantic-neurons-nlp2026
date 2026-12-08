from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import torch


@dataclass
class AttributionExample:
    text: str
    position: int
    activation: float
    token: str = ""
    sequence_id: int = -1


def extract_input_gradient_footprints(
    model,
    tokenizer,
    examples: Iterable[AttributionExample],
    layer_idx: int,
    neuron_idx: int,
    activation_type: str = "post",
    max_length: int = 256,
) -> tuple[np.ndarray, list[dict]]:
    """
    Extract elementwise residual-input * activation-gradient footprints.

    For 'pre', attributes dense_h_to_4h output before the MLP activation.
    For 'post', attributes the activation applied by the MLP act module.
    """
    if activation_type not in {"pre", "post"}:
        raise ValueError("activation_type must be 'pre' or 'post'")

    model.eval()
    device = next(model.parameters()).device
    mlp = model.gpt_neox.layers[layer_idx].mlp
    hidden = mlp.dense_h_to_4h

    footprints = []
    records = []

    for example in examples:
        inputs = tokenizer(
            example.text,
            return_tensors="pt",
            truncation=True,
            max_length=max_length,
        )
        input_ids = inputs["input_ids"]
        attention_mask = inputs.get("attention_mask")
        position = int(example.position)

        if position < 0 or position >= input_ids.shape[1]:
            continue
        if attention_mask is not None and not bool(attention_mask[0, position]):
            continue

        residual_input = {}
        captured_activation = {}

        def capture_residual(module, args):
            x = args[0]
            x = x.detach().requires_grad_(True)
            residual_input["x"] = x
            return (x,)

        def capture_pre(module, args, output):
            captured_activation["pre"] = output

        def capture_post(module, args, output):
            captured_activation["post"] = output

        handles = [
            hidden.register_forward_pre_hook(capture_residual),
            hidden.register_forward_hook(capture_pre),
            mlp.act.register_forward_hook(capture_post),
        ]

        try:
            inputs = {key: value.to(device) for key, value in inputs.items()}
            with torch.enable_grad():
                model(**inputs)
                x = residual_input["x"]
                activation = captured_activation[activation_type]
                target = activation[0, position, neuron_idx]
                gradient = torch.autograd.grad(
                    target,
                    x,
                    allow_unused=False,
                    retain_graph=False,
                )[0]
                footprint = x[0, position].detach() * gradient[0, position]
        finally:
            for handle in handles:
                handle.remove()

        footprint = footprint.float().cpu().numpy()
        footprints.append(footprint)
        tokens = tokenizer.convert_ids_to_tokens(input_ids[0].tolist())
        records.append({
            "sequence_id": example.sequence_id,
            "position": position,
            "token": tokens[position] if position < len(tokens) else "",
            "activation": float(example.activation),
            "text": example.text,
        })

    if not footprints:
        return np.empty((0, 0), dtype=np.float32), records
    return np.stack(footprints), records


def normalize_footprints(footprints: np.ndarray) -> np.ndarray:
    if footprints.ndim != 2:
        raise ValueError("footprints must be a 2-D array")
    if len(footprints) == 0:
        return footprints.copy()

    normalized = footprints.astype(np.float64, copy=True)
    norms = np.linalg.norm(normalized, axis=1, keepdims=True)
    return normalized / np.maximum(norms, 1e-12)


def cosine_distance_matrix(footprints: np.ndarray) -> np.ndarray:
    normalized = normalize_footprints(footprints)
    if len(normalized) == 0:
        return np.empty((0, 0), dtype=np.float64)
    similarity = normalized @ normalized.T
    return np.clip(1.0 - similarity, 0.0, 2.0)


def cluster_footprints(
    footprints: np.ndarray,
    eps: float = 0.30,
    min_samples: int = 3,
) -> np.ndarray:
    """
    Density-based clustering on cosine distance.

    Returns labels; -1 means noise/unclustered. eps is the maximum cosine
    distance between neighboring footprints.
    """
    n_examples = len(footprints)
    if n_examples == 0:
        return np.empty(0, dtype=np.int64)

    distances = cosine_distance_matrix(footprints)
    neighbor_lists = [
        set(np.flatnonzero(distances[index] <= eps).tolist())
        for index in range(n_examples)
    ]
    visited = np.zeros(n_examples, dtype=bool)
    labels = np.full(n_examples, -1, dtype=np.int64)
    cluster_id = 0

    for seed in range(n_examples):
        if visited[seed]:
            continue
        visited[seed] = True
        neighbors = neighbor_lists[seed]

        if len(neighbors) < min_samples:
            continue

        labels[seed] = cluster_id
        queue = list(neighbors - {seed})

        while queue:
            point = queue.pop()
            if not visited[point]:
                visited[point] = True
                point_neighbors = neighbor_lists[point]
                if len(point_neighbors) >= min_samples:
                    queue.extend(point_neighbors - set(queue))

            if labels[point] == -1:
                labels[point] = cluster_id

        cluster_id += 1

    return labels


def cluster_metrics(
    footprints: np.ndarray,
    labels: np.ndarray,
) -> dict:
    normalized = normalize_footprints(footprints)
    cluster_ids = sorted(set(labels.tolist()) - {-1})
    cluster_sizes = {
        int(cluster_id): int(np.sum(labels == cluster_id))
        for cluster_id in cluster_ids
    }

    cohesion = {}
    for cluster_id in cluster_ids:
        indices = np.flatnonzero(labels == cluster_id)
        if len(indices) < 2:
            cohesion[int(cluster_id)] = 1.0
            continue
        similarities = normalized[indices] @ normalized[indices].T
        upper = similarities[np.triu_indices(len(indices), k=1)]
        cohesion[int(cluster_id)] = float(upper.mean()) if len(upper) else 1.0

    separation = {}
    for cluster_id in cluster_ids:
        own = normalized[labels == cluster_id]
        own_centroid = own.mean(axis=0)
        own_centroid /= max(np.linalg.norm(own_centroid), 1e-12)
        values = []
        for other_id in cluster_ids:
            if other_id == cluster_id:
                continue
            other = normalized[labels == other_id]
            other_centroid = other.mean(axis=0)
            other_centroid /= max(np.linalg.norm(other_centroid), 1e-12)
            values.append(float(own_centroid @ other_centroid))
        separation[int(cluster_id)] = (
            float(1.0 - max(values)) if values else 1.0
        )

    assigned = int(np.sum(labels != -1))
    return {
        "cluster_sizes": cluster_sizes,
        "cohesion": cohesion,
        "separation": separation,
        "coverage": assigned / len(labels) if len(labels) else 0.0,
        "noise_count": int(np.sum(labels == -1)),
        "n_clusters": len(cluster_ids),
    }


def classify_candidate(
    metrics: dict,
    *,
    min_cluster_size: int = 5,
    min_polysemantic_clusters: int = 2,
    min_cluster_coverage: float = 0.50,
    min_cluster_separation: float = 0.10,
) -> str:
    supported = [
        cluster_id
        for cluster_id, size in metrics["cluster_sizes"].items()
        if size >= min_cluster_size
    ]
    supported_coverage = sum(
        metrics["cluster_sizes"][cluster_id] for cluster_id in supported
    ) / max(sum(metrics["cluster_sizes"].values()) + metrics["noise_count"], 1)

    separations = [
        metrics["separation"][cluster_id]
        for cluster_id in supported
    ]

    if (
        len(supported) >= min_polysemantic_clusters
        and supported_coverage >= min_cluster_coverage
        and len(separations) >= min_polysemantic_clusters
        and min(separations) >= min_cluster_separation
    ):
        return "polysemantic"
    if len(supported) == 1 and metrics["coverage"] >= min_cluster_coverage:
        return "monosemantic"
    return "uncertain"
