
from pathlib import Path

import pandas as pd
import torch


class StreamingActivationAccumulator:
    def __init__(self, layers, n_neurons, top_k=20):
        self.layers = list(layers)
        self.n_neurons = n_neurons
        self.top_k = top_k

        self.state = {}

        for layer in self.layers:
            self.state[layer] = {
                "sum": torch.zeros(n_neurons, dtype=torch.float64),
                "sum_sq": torch.zeros(n_neurons, dtype=torch.float64),
                "max": torch.full(
                    (n_neurons,), float("-inf"), dtype=torch.float32
                ),
                "positive": torch.zeros(n_neurons, dtype=torch.int64),
                "count": 0,

                # Shape: [top_k, n_neurons]
                "top_values": torch.full(
                    (top_k, n_neurons),
                    float("-inf"),
                    dtype=torch.float32,
                ),
                "top_sequence_ids": torch.full(
                    (top_k, n_neurons), -1, dtype=torch.long
                ),
                "top_token_positions": torch.full(
                    (top_k, n_neurons), -1, dtype=torch.long
                ),
            }

    def update(
        self,
        layer,
        activations,
        attention_mask,
        sequence_ids,
    ):
        """
        Update statistics for one layer.

        activations: [batch, seq_len, n_neurons]
        attention_mask: [batch, seq_len]
        sequence_ids: [batch], IDs in the original dataset
        """
        s = self.state[layer]

        values = activations.detach().float().cpu()
        mask = attention_mask.detach().bool().cpu()

        batch_size, seq_len, n_neurons = values.shape

        assert n_neurons == self.n_neurons

        flat_mask = mask.reshape(-1)
        valid_flat_indices = torch.nonzero(
            flat_mask, as_tuple=True
        )[0]

        if len(valid_flat_indices) == 0:
            return

        valid_values = values.reshape(-1, n_neurons)[valid_flat_indices]

        # Streaming distribution statistics.
        s["sum"] += valid_values.double().sum(dim=0)
        s["sum_sq"] += valid_values.double().square().sum(dim=0)
        s["max"] = torch.maximum(
            s["max"], valid_values.max(dim=0).values
        )
        s["min"] = torch.minimum(
            s.setdefault("min", torch.full(
                (n_neurons,), float("inf"), dtype=torch.float32
            )),
            valid_values.min(dim=0).values,
        )
        s["positive"] += (valid_values > 0).sum(dim=0)
        s["negative"] = s.setdefault(
            "negative", torch.zeros(n_neurons, dtype=torch.int64)
        ) + (valid_values < 0).sum(dim=0)
        s["count"] += valid_values.shape[0]

        # Find the top-K positions in this batch for every neuron.
        k = min(self.top_k, valid_values.shape[0])

        batch_top_values, batch_top_indices = torch.topk(
            valid_values,
            k=k,
            dim=0,
        )

        # Map local positions back to original document/token positions.
        flat_indices = valid_flat_indices[batch_top_indices]

        sequence_ids = sequence_ids.detach().cpu()
        batch_sequence_ids = sequence_ids[
            flat_indices // seq_len
        ]
        batch_token_positions = flat_indices % seq_len

        # Merge previous top-K with this batch's top-K.
        candidate_values = torch.cat(
            [s["top_values"], batch_top_values], dim=0
        )
        candidate_sequences = torch.cat(
            [s["top_sequence_ids"], batch_sequence_ids], dim=0
        )
        candidate_positions = torch.cat(
            [s["top_token_positions"], batch_token_positions], dim=0
        )

        new_values, selected_indices = torch.topk(
            candidate_values,
            k=self.top_k,
            dim=0,
        )

        s["top_values"] = new_values
        s["top_sequence_ids"] = torch.gather(
            candidate_sequences, 0, selected_indices
        )
        s["top_token_positions"] = torch.gather(
            candidate_positions, 0, selected_indices
        )

    def statistics_dataframe(self, layer):
        s = self.state[layer]
        count = s["count"]

        if count == 0:
            raise ValueError(f"No activations recorded for layer {layer}")

        mean = s["sum"] / count
        variance = (s["sum_sq"] / count) - mean.square()
        std = variance.clamp(min=0).sqrt()

        return pd.DataFrame({
            "neuron": range(self.n_neurons),
            "mean": mean.numpy(),
            "std": std.numpy(),
            "min": s.get(
                "min",
                torch.full((self.n_neurons,), float("nan"))
            ).numpy(),
            "max": s["max"].numpy(),
            "positive_fraction": (
                s["positive"].double() / count
            ).numpy(),
            "negative_fraction": (
                s.get(
                    "negative",
                    torch.zeros(self.n_neurons, dtype=torch.int64),
                ).double() / count
            ).numpy(),
            "token_count": count,
        })

    def top_contexts_dataframe(self, layer):
        s = self.state[layer]
        records = []

        values = s["top_values"]
        sequence_ids = s["top_sequence_ids"]
        positions = s["top_token_positions"]

        for neuron in range(self.n_neurons):
            for rank in range(self.top_k):
                seq_id = sequence_ids[rank, neuron].item()

                if seq_id < 0:
                    continue

                records.append({
                    "neuron": neuron,
                    "rank": rank + 1,
                    "activation": values[rank, neuron].item(),
                    "sequence_id": seq_id,
                    "token_position": positions[rank, neuron].item(),
                })

        return pd.DataFrame(records)

    def state_dict(self):
        return {
            "layers": self.layers,
            "n_neurons": self.n_neurons,
            "top_k": self.top_k,
            "state": self.state,
        }

    def load_state_dict(self, state_dict):
        if state_dict["layers"] != self.layers:
            raise ValueError("Checkpoint layer configuration mismatch")

        if state_dict["n_neurons"] != self.n_neurons:
            raise ValueError("Checkpoint neuron count mismatch")

        if state_dict["top_k"] != self.top_k:
            raise ValueError("Checkpoint top_k mismatch")

        self.state = state_dict["state"]

    def save_results(self, output_dir, activation_name=None):
        output_dir = Path(output_dir)

        stats_dir = output_dir / (
            "statistics"
            if activation_name is None
            else f"{activation_name}_statistics"
        )
        contexts_dir = output_dir / (
            "top_contexts"
            if activation_name is None
            else f"{activation_name}_top_contexts"
        )

        stats_dir.mkdir(parents=True, exist_ok=True)
        contexts_dir.mkdir(parents=True, exist_ok=True)

        for layer in self.layers:
            self.statistics_dataframe(layer).to_parquet(
                stats_dir / f"layer_{layer:02d}.parquet",
                index=False,
            )

            self.top_contexts_dataframe(layer).to_parquet(
                contexts_dir / f"layer_{layer:02d}.parquet",
                index=False,
            )
