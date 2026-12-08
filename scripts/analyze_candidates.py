import argparse
import json
from pathlib import Path

import numpy as np

from pythia_explorer.candidate_analysis import (
    enrich_contexts,
    load_discovery_outputs,
    shortlist_neurons,
)
from pythia_explorer.config import load_config
from pythia_explorer.model_loader import load_model
from pythia_explorer.polysemanticity import (
    AttributionExample,
    classify_candidate,
    cluster_footprints,
    cluster_metrics,
    extract_input_gradient_footprints,
)
from pythia_explorer.visualize_neurons import (
    neuron_markdown_report,
    plot_activation_values,
)


def parse_neuron(value):
    layer, neuron = value.split(":")
    return int(layer), int(neuron)


def main():
    parser = argparse.ArgumentParser(
        description="Screen and visualize candidate Pythia neurons."
    )
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--analysis-dir", default=None)
    parser.add_argument("--activation-type", choices=("pre", "post"), default="post")
    parser.add_argument("--rank-as", choices=("polysemantic", "monosemantic"), default="polysemantic")
    parser.add_argument("--top-n", type=int, default=20)
    parser.add_argument("--layers", nargs="+", type=int)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument(
        "--attribution-neurons",
        nargs="+",
        help="Explicit layer:neuron pairs for targeted attribution.",
    )
    parser.add_argument(
        "--attribution-top",
        type=int,
        default=0,
        help="Number of shortlist neurons to run through attribution.",
    )
    parser.add_argument("--cluster-eps", type=float, default=0.30)
    parser.add_argument("--cluster-min-samples", type=int, default=3)
    parser.add_argument("--cluster-min-size", type=int, default=5)
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    analysis_dir = Path(args.analysis_dir or output_dir / "candidate_analysis")
    analysis_dir.mkdir(parents=True, exist_ok=True)

    stats, contexts, run_config = load_discovery_outputs(
        output_dir,
        activation_type=args.activation_type,
        layers=args.layers,
    )
    contexts = enrich_contexts(contexts, output_dir)
    shortlist = shortlist_neurons(
        stats,
        contexts,
        rank_as=args.rank_as,
        top_n=args.top_n,
        layers=args.layers,
        activation_type=args.activation_type,
    )

    shortlist.to_csv(analysis_dir / "ranked_candidates.csv", index=False)
    shortlist.to_json(
        analysis_dir / "ranked_candidates.json",
        orient="records",
        indent=2,
    )

    report_sections = [
        f"# Candidate neuron report",
        f"",
        f"- Source: `{output_dir}`",
        f"- Activation type: `{args.activation_type}`",
        f"- Ranking: `{args.rank_as}`",
        f"- top_k: {args.top_k}",
    ]
    for _, row in shortlist.iterrows():
        layer_contexts = contexts[
            (contexts["layer"] == int(row["layer"]))
            & (contexts["neuron"] == int(row["neuron"]))
        ].sort_values("rank")

        neuron_dir = (
            analysis_dir
            / f"layer_{int(row['layer']):02d}"
            / f"neuron_{int(row['neuron']):05d}"
        )
        neuron_dir.mkdir(parents=True, exist_ok=True)
        layer_contexts.to_json(
            neuron_dir / "contexts.json",
            orient="records",
            indent=2,
        )
        plot_activation_values(
            layer_contexts,
            row,
            neuron_dir / "activation_values.png",
        )
        report_sections.append(
            neuron_markdown_report(row, layer_contexts)
        )

    with (analysis_dir / "report.md").open("w", encoding="utf-8") as f:
        f.write("\n\n".join(report_sections))

    reproducibility = {
        "run_config": run_config,
        "activation_type": args.activation_type,
        "rank_as": args.rank_as,
        "top_n": args.top_n,
        "layers": args.layers,
        "warning": "Candidate classifications are hypotheses for manual inspection.",
    }
    with (analysis_dir / "criteria.json").open("w", encoding="utf-8") as f:
        json.dump(reproducibility, f, indent=2)

    if args.attribution_neurons or args.attribution_top:
        explicit = [
            parse_neuron(value)
            for value in (args.attribution_neurons or [])
        ]
        selected = explicit
        if args.attribution_top:
            selected = [
                (int(row["layer"]), int(row["neuron"]))
                for _, row in shortlist.head(args.attribution_top).iterrows()
            ]
            selected = list(dict.fromkeys(explicit + selected))

        config = load_config()
        model, tokenizer = load_model(config.model)
        attribution_dir = analysis_dir / "attribution"
        attribution_dir.mkdir(parents=True, exist_ok=True)

        for layer_idx, neuron_idx in selected:
            neuron_contexts = contexts[
                (contexts["layer"] == layer_idx)
                & (contexts["neuron"] == neuron_idx)
            ].sort_values("rank").head(args.top_k)
            examples = [
                AttributionExample(
                    text=str(row["text"]),
                    position=int(row["token_position"]),
                    activation=float(row["activation"]),
                    sequence_id=int(row["sequence_id"]),
                )
                for _, row in neuron_contexts.iterrows()
                if str(row.get("text", "")).strip()
            ]

            footprints, records = extract_input_gradient_footprints(
                model=model,
                tokenizer=tokenizer,
                examples=examples,
                layer_idx=layer_idx,
                neuron_idx=neuron_idx,
                activation_type=args.activation_type,
                max_length=int(run_config.get("max_length", 256)),
            )

            neuron_report = {
                "layer": layer_idx,
                "neuron": neuron_idx,
                "activation_type": args.activation_type,
                "n_examples": len(records),
                "eps": args.cluster_eps,
                "min_samples": args.cluster_min_samples,
                "warning": "Candidate classifications are hypotheses for manual inspection.",
            }
            if len(footprints):
                labels = cluster_footprints(
                    footprints,
                    eps=args.cluster_eps,
                    min_samples=args.cluster_min_samples,
                )
                metrics = cluster_metrics(footprints, labels)
                classification = classify_candidate(
                    metrics,
                    min_cluster_size=args.cluster_min_size,
                )
                neuron_report.update(metrics)
                neuron_report["classification"] = classification
                for index, record in enumerate(records):
                    record["cluster"] = int(labels[index])

                for cluster_id in sorted(set(labels.tolist()) - {-1}):
                    indices = np.flatnonzero(labels == cluster_id)
                    representatives = [
                        records[int(index)]
                        for index in indices[:5]
                    ]
                    neuron_report.setdefault("representative_contexts", {})[
                        str(cluster_id)
                    ] = representatives
            else:
                neuron_report["classification"] = "uncertain"
                neuron_report["warning"] = "No attribution examples collected."

            neuron_report["records"] = records
            neuron_path = attribution_dir / f"layer_{layer_idx:02d}_neuron_{neuron_idx:05d}.json"
            with neuron_path.open("w", encoding="utf-8") as f:
                json.dump(neuron_report, f, indent=2)

    print(f"Saved candidate report to {analysis_dir}")


if __name__ == "__main__":
    main()
