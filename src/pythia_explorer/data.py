
import json
import random
from pathlib import Path

from datasets import load_dataset


PILE_DATASET = "EleutherAI/pile_val_test"
PILE_SPLIT = "validation"


def load_pile_validation(
    n_texts=20_000,
    seed=42,
    min_chars=200,
):
    """
    Uniform document-level reservoir sample from The Pile validation split.

    Returns:
        list[dict]: Each item contains text and source.
    """
    dataset = load_dataset(
        PILE_DATASET,
        split=PILE_SPLIT,
        streaming=True,
    )

    rng = random.Random(seed)
    reservoir = []
    eligible_count = 0

    for row in dataset:
        text = row.get("text", "").strip()

        if len(text) < min_chars:
            continue

        metadata = row.get("meta", {})
        if isinstance(metadata, str):
            try:
                metadata = json.loads(metadata)
            except json.JSONDecodeError:
                metadata = {}

        item = {
            "text": text,
            "source": metadata.get("pile_set_name", "unknown"),
        }

        eligible_count += 1

        if len(reservoir) < n_texts:
            reservoir.append(item)
        else:
            j = rng.randrange(eligible_count)
            if j < n_texts:
                reservoir[j] = item

    if len(reservoir) < n_texts:
        raise ValueError(
            f"Only found {len(reservoir)} eligible documents."
        )

    return reservoir


def save_dataset(texts, path):
    """Save selected documents as JSONL."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as f:
        for i, item in enumerate(texts):
            record = {
                "sequence_id": i,
                "text": item["text"],
                "source": item["source"],
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def load_saved_dataset(path):
    """Load a previously sampled dataset."""
    with Path(path).open("r", encoding="utf-8") as f:
        return [
            {
                "sequence_id": row["sequence_id"],
                "text": row["text"],
                "source": row["source"],
            }
            for row in map(json.loads, f)
        ]
