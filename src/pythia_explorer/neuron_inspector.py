
import torch

from .activations import top_activating_positions


def inspect_neuron(model, layer_idx, neuron_idx):
    """
    Return weights and basic properties of one MLP neuron.

    Input weight: direction read from the layer's hidden state.
    Output weight: direction written into the residual stream.
    """
    mlp = model.gpt_neox.layers[layer_idx].mlp

    if not 0 <= neuron_idx < mlp.dense_h_to_4h.out_features:
        raise IndexError("Neuron index out of range")

    input_weight = mlp.dense_h_to_4h.weight[neuron_idx].detach().cpu()
    output_weight = mlp.dense_4h_to_h.weight[:, neuron_idx].detach().cpu()

    input_bias = mlp.dense_h_to_4h.bias[neuron_idx].detach().cpu()
    output_bias = mlp.dense_4h_to_h.bias.detach().cpu()

    return {
        "layer": layer_idx,
        "neuron": neuron_idx,
        "input_weight": input_weight,
        "output_weight": output_weight,
        "input_bias": input_bias,
        "output_bias": output_bias,
        "input_norm": input_weight.norm().item(),
        "output_norm": output_weight.norm().item(),
    }


def inspect_neuron_activations(
    activation_batches,
    tokenizer,
    layer_idx,
    neuron_idx,
    top_k=20,
):
    """Find the text contexts with the strongest neuron activations."""
    return top_activating_positions(
        activation_batches=activation_batches,
        tokenizer=tokenizer,
        layer_idx=layer_idx,
        neuron_idx=neuron_idx,
        top_k=top_k,
        activation_type="post",
    )


def cosine_similarity(vector_a, vector_b):
    """Cosine similarity between two weight vectors."""
    a = vector_a.float().flatten()
    b = vector_b.float().flatten()

    if a.shape != b.shape:
        raise ValueError("Vectors must have the same shape")

    return torch.nn.functional.cosine_similarity(
        a.unsqueeze(0),
        b.unsqueeze(0),
    ).item()


def compare_neurons(model, layer_a, neuron_a, layer_b, neuron_b):
    """
    Compare input and output weights of two neurons.

    Only directly comparable when the vectors have matching dimensions.
    """
    a = inspect_neuron(model, layer_a, neuron_a)
    b = inspect_neuron(model, layer_b, neuron_b)

    return {
        "input_cosine": cosine_similarity(
            a["input_weight"], b["input_weight"]
        ),
        "output_cosine": cosine_similarity(
            a["output_weight"], b["output_weight"]
        ),
    }
