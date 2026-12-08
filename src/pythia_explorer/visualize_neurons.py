from __future__ import annotations

from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


def format_context(context: pd.Series) -> str:
    position = int(context["token_position"])
    text = str(context.get("text", "")).replace("\n", " ").strip()
    token = str(context.get("token", ""))
    preview = text if text else token
    if len(preview) > 240:
        preview = preview[:240] + "..."
    return f"{float(context['activation']):.6g}  pos={position}  {preview}"


def neuron_markdown_report(
    row: pd.Series,
    contexts: pd.DataFrame,
) -> str:
    lines = [
        f"## Layer {int(row['layer'])}, neuron {int(row['neuron'])}",
        f"- Activation type: `{row['activation_type']}`",
        f"- Rank: {int(row['rank'])}",
        f"- mean: {float(row['mean']):.6g}",
        f"- std: {float(row['std']):.6g}",
        f"- max: {float(row['max']):.6g}",
        f"- positive fraction: {float(row.get('positive_fraction', 0.0)):.3g}",
        f"- context diversity: {float(row.get('context_diversity', 0.0)):.3g}",
        f"- score: {float(row.get('polysemantic_score', row.get('monosemantic_score', 0.0))):.3g}",
    ]
    if row.get("warning"):
        lines.append(f"- Warning: {row['warning']}")

    lines.append("\n### Top activating contexts")
    if contexts.empty:
        lines.append("- No contexts available.")
    else:
        for _, context in contexts.head(20).iterrows():
            lines.append(f"- `{format_context(context)}`")
    return "\n".join(lines)


def plot_activation_values(
    contexts: pd.DataFrame,
    row: pd.Series,
    output_path: Path | str,
) -> Path:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(8, 4))
    if contexts.empty:
        ax.text(0.5, 0.5, "No top contexts", ha="center", va="center")
    else:
        ax.bar(
            range(len(contexts)),
            contexts.sort_values("rank")["activation"],
        )
        ax.set_xlabel("Top-context rank")
        ax.set_ylabel("Activation")

    ax.set_title(
        f"Layer {int(row['layer'])}, neuron {int(row['neuron'])} "
        f"({row['activation_type']})"
    )
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path
