
import torch


def tokenize_text(text, tokenizer, max_length=None):
    """
    Tokenize one text or a batch of texts.

    Returns tensors on the same device as the model should use.
    """
    kwargs = {
        "return_tensors": "pt",
        "padding": isinstance(text, (list, tuple)),
        "truncation": max_length is not None,
    }

    if max_length is not None:
        kwargs["max_length"] = max_length

    return tokenizer(text, **kwargs)


def run_inference(
    model,
    tokenizer,
    text,
    max_length=None,
):
    """
    Run a forward pass and return inputs and model outputs.

    `text` can be a string or a list of strings.
    """
    device = next(model.parameters()).device

    inputs = tokenize_text(
        text,
        tokenizer,
        max_length=max_length,
    ).to(device)

    model.eval()

    with torch.inference_mode():
        outputs = model(**inputs)

    return {
        "inputs": inputs,
        "input_ids": inputs["input_ids"],
        "attention_mask": inputs.get("attention_mask"),
        "logits": outputs.logits,
        "outputs": outputs,
    }


def decode_tokens(input_ids, tokenizer):
    """Decode each token ID separately for inspection."""
    if input_ids.ndim == 1:
        input_ids = input_ids.unsqueeze(0)

    return [
        tokenizer.convert_ids_to_tokens(sequence.tolist())
        for sequence in input_ids
    ]
