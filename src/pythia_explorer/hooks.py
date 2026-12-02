
class HookManager:
    """
    Register forward hooks on selected model modules.

    Captured outputs are detached from the computation graph.
    By default, they are copied to CPU to avoid accumulating
    tensors in GPU memory.
    """

    def __init__(self, model, to_cpu=True):
        self.model = model
        self.to_cpu = to_cpu
        self.activations = {}
        self.handles = []

    def _get_hook(self, name):
        def hook(module, inputs, output):
            # Some modules may return tuples.
            tensor = output[0] if isinstance(output, tuple) else output

            if self.to_cpu:
                tensor = tensor.detach().cpu()
            else:
                tensor = tensor.detach()

            self.activations[name] = tensor.clone()

        return hook

    def add_hook(self, module_name):
        """Register a hook on a module identified by its model path."""

        module = self.model.get_submodule(module_name)

        handle = module.register_forward_hook(
            self._get_hook(module_name)
        )

        self.handles.append(handle)
        return handle

    def add_mlp_hooks(self, layer_idx):
        """Register hooks on the three main MLP components."""

        base = f"gpt_neox.layers.{layer_idx}.mlp"

        names = {
            "pre": f"{base}.dense_h_to_4h",
            "post": f"{base}.act",
            "output": f"{base}.dense_4h_to_h",
        }

        for name in names.values():
            self.add_hook(name)

        return names

    def clear(self):
        """Remove all registered hooks and clear captured tensors."""

        for handle in self.handles:
            handle.remove()

        self.handles.clear()
        self.activations.clear()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.clear()
