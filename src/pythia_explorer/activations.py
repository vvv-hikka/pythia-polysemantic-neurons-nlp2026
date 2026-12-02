
import torch
from .hooks import HookManager


def iter_mlp_activations(
    model,
    tokenizer,
    texts,
    layers,
    batch_size=8,
    max_length=128,
):
    """
    Yield MLP activations batch by batch.

    Each yielded item contains:
        texts
        input_ids
        attention_mask
        tokens
        activations[layer_idx]["pre" | "post" | "output"]

    Activation tensors have shape [batch, sequence, features].
    They are stored on CPU.
    """
    if isinstance(texts, str):
        texts = [texts]

    model.eval()
    device = next(model.parameters()).device

    for start in range(0, len(texts), batch_size):
        batch_texts = texts[start:start + batch_size]

        inputs = tokenizer(
            batch_texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_length,
        ).to(device)

        with HookManager(model) as hooks:
            layer_names = {
                layer: hooks.add_mlp_hooks(layer)
                for layer in layers
            }

            with torch.inference_mode():
                model(**inputs)

        tokens = [
            tokenizer.convert_ids_to_tokens(ids)
            for ids in inputs["input_ids"].cpu().tolist()
        ]

        activations = {
            layer: {
                key: hooks.activations[name]
                for key, name in layer_names[layer].items()
            }
            for layer in layers
        }

        yield {
            "texts": batch_texts,
            "input_ids": inputs["input_ids"].cpu(),
            "attention_mask": inputs["attention_mask"].cpu(),
            "tokens": tokens,
            "activations": activations,
        }


def top_activating_positions(
    activation_batches,
    tokenizer,
    layer_idx,
    neuron_idx,
    top_k=20,
    context_window=5,
    activation_type="post",
):
    """
    Find the highest-activating token positions for a neuron.

    Returns a list of dictionaries containing the activation,
    token, position, source text and surrounding context.
    """
    candidates = []

    for batch in activation_batches:
        values = batch["activations"][layer_idx][activation_type]
        mask = batch["attention_mask"]

        for batch_idx in range(values.shape[0]):
            for position in range(values.shape[1]):
                if not mask[batch_idx, position]:
                    continue

                candidates.append({
                    "activation": values[
                        batch_idx, position, neuron_idx
                    ].item(),
                    "batch_idx": batch_idx,
                    "position": position,
                    "text": batch["texts"][batch_idx],
                    "input_ids": batch["input_ids"][batch_idx],
                    "tokens": batch["tokens"][batch_idx],
                })

    candidates.sort(
        key=lambda item: item["activation"],
        reverse=True,
    )

    results = []

    for item in candidates[:top_k]:
        position = item["position"]
        tokens = item["tokens"]

        left = max(0, position - context_window)
        right = min(len(tokens), position + context_window + 1)

        results.append({
            "activation": item["activation"],
            "position": position,
            "token": tokens[position],
            "text": item["text"],
            "context": tokenizer.convert_tokens_to_string(
                tokens[left:right]
            ),
        })

    return results


def activation_statistics(activation):
    """Basic statistics for an activation tensor."""
    x = activation.float()

    return {
        "mean": x.mean().item(),
        "std": x.std().item(),
        "min": x.min().item(),
        "max": x.max().item(),
        "fraction_positive": (x > 0).float().mean().item(),
    }
