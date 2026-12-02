
import torch


class NeuronIntervention:
    """
    Temporarily modify one neuron's post-GELU activation.

    Modes:
        ablate: set the neuron's activation to zero.
        steer: add `value` to its activation at every token position.
    """

    def __init__(
        self,
        model,
        layer_idx,
        neuron_idx,
        mode="ablate",
        value=0.0,
    ):
        if mode not in {"ablate", "steer"}:
            raise ValueError("mode must be 'ablate' or 'steer'")

        self.model = model
        self.layer_idx = layer_idx
        self.neuron_idx = neuron_idx
        self.mode = mode
        self.value = value
        self.handle = None

        mlp = model.gpt_neox.layers[layer_idx].mlp

        if not 0 <= neuron_idx < mlp.dense_h_to_4h.out_features:
            raise IndexError("Neuron index out of range")

        self.module = mlp.act

    def _hook(self, module, inputs, output):
        modified = output.clone()

        if self.mode == "ablate":
            modified[..., self.neuron_idx] = 0

        elif self.mode == "steer":
            modified[..., self.neuron_idx] += self.value

        return modified

    def __enter__(self):
        self.handle = self.module.register_forward_hook(self._hook)
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        if self.handle is not None:
            self.handle.remove()
            self.handle = None


def compare_intervention(
    model,
    tokenizer,
    text,
    layer_idx,
    neuron_idx,
    mode="ablate",
    value=0.0,
):
    """
    Compare next-token logits with and without an intervention.

    Returns logits for the final input position.
    """
    device = next(model.parameters()).device

    inputs = tokenizer(text, return_tensors="pt").to(device)

    model.eval()

    with torch.inference_mode():
        baseline = model(**inputs).logits[0, -1].detach().cpu()

        with NeuronIntervention(
            model,
            layer_idx,
            neuron_idx,
            mode=mode,
            value=value,
        ):
            intervened = model(**inputs).logits[0, -1].detach().cpu()

    difference = intervened - baseline

    return {
        "baseline_logits": baseline,
        "intervened_logits": intervened,
        "logit_difference": difference,
        "max_absolute_change": difference.abs().max().item(),
        "mean_absolute_change": difference.abs().mean().item(),
    }
