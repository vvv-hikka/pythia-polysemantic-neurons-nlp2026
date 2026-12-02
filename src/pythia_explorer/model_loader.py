import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def get_device(device="auto"):
    """Resolve the device used for model inference."""

    if device == "auto":
        return torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

    return torch.device(device)


def load_model(config):
    """
    Load a Pythia model at a specified training checkpoint.

    Args:
        config: ModelConfig instance.

    Returns:
        model, tokenizer
    """

    revision = f"step{config.checkpoint_step}"
    device = get_device(config.device)

    print(f"Loading {config.name}")
    print(f"Checkpoint: {revision}")
    print(f"Device: {device}")

    tokenizer_kwargs = {"revision": revision}
    model_kwargs = {"revision": revision}

    if config.cache_dir is not None:
        tokenizer_kwargs["cache_dir"] = config.cache_dir
        model_kwargs["cache_dir"] = config.cache_dir

    tokenizer = AutoTokenizer.from_pretrained(
        config.name,
        **tokenizer_kwargs,
    )

    model = AutoModelForCausalLM.from_pretrained(
        config.name,
        **model_kwargs,
    )

    # Set a padding token for batched inputs if one is not defined.
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model.config.pad_token_id = tokenizer.pad_token_id

    model.to(device)
    model.eval()

    return model, tokenizer