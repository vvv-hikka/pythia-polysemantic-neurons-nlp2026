# Pythia-160M Polysemantic Neuron Analysis

This project analyzes MLP neuron activations in Pythia-160M across training checkpoints. It compares neuron contribution-vector clustering with a context-aware extension and tracks selected neurons over time. These results measure cluster structure and activation retention; they do not establish causal superposition or recursive generalization.

## Reproduce in Google Colab

The notebooks are designed for Google Colab. Open a notebook, mount Google Drive, and run the cells in order.

### Completed Drive layout

The completed results are stored in the shared Google Drive folder:

- `pythia-polysemantic-neurons-nlp2026/discovery_top400/` — 20,000-document discovery run, post-activation statistics, and top-400 contexts
- `pythia-polysemantic-neurons-nlp2026/discovery_top400/polysemanticity_clustering/` — SPICE-style neuron contribution-vector clustering results
- `pythia-polysemantic-neurons-nlp2026/context_history/` — retained-context and semantic-cluster checkpoint analysis

The Colab path for these folders is:

```text
/content/drive/MyDrive/pythia-polysemantic-neurons-nlp2026/discovery_top400
/content/drive/MyDrive/pythia-polysemantic-neurons-nlp2026/context_history
```

Each notebook finds or installs the repository itself. Select a GPU runtime for model inference.

### Notebooks

1. `notebooks/discovery_run.ipynb`
   Runs the discovery pass and writes `discovery_top400/`.
2. `notebooks/discovery_run_analysis.ipynb`
   Extracts neuron embeddings and writes SPICE clustering outputs under `polysemanticity_clustering/`.
3. `notebooks/context_history.ipynb`
   Reuses the top-400 discovery artifacts and writes history, context, fixed-context, and retention CSV files under `context_history/`.
4. `notebooks/tests.ipynb`
   Contains package and inference checks.

For Colab:

```python
from google.colab import drive
drive.mount("/content/drive")
```

The context-history notebook uses:

```python
DISCOVERY_DIR = Path(
    "/content/drive/MyDrive/pythia-polysemantic-neurons-nlp2026/discovery_top400"
)
OUTPUT_DIR = Path(
    "/content/drive/MyDrive/pythia-polysemantic-neurons-nlp2026/context_history"
)
```

Set `PILOT = False` for the full context-history run. Set it to `True` for a small checkpoint test.

## Discovery configuration

The completed discovery run uses:

| Setting | Value |
|---|---|
| Model | `EleutherAI/pythia-160m` |
| Final checkpoint | 143000 |
| Dataset | `EleutherAI/pile_val_test`, validation split |
| Documents | 20,000 |
| Sampling | Reservoir sampling, seed 42, minimum 200 characters |
| Layers | 0–11 |
| Activation type | Post activation |
| Sequence length | 256 tokens |
| Batch size | 32 |
| Stored contexts per neuron | 400 |

The context-history method then uses:

| Setting | Value |
|---|---|
| Initial neurons | Every 60th neuron in each of 12 layers: 624 neurons |
| Activation threshold | 0.6 × checkpoint maximum |
| Neuron clustering threshold | 0.75 |
| Context clustering threshold | 0.45 |
| Minimum cluster size | 3 |
| Context embedding model | `sentence-transformers/all-MiniLM-L6-v2` |
| Context window | 48 preceding tokens |
| Checkpoints | 0, 1, 16, 256, 1000, 3000, 13000, ..., 143000 |

The code classifies the final checkpoint first. It tracks only neurons classified as `different_contexts`. Cluster labels are local to a checkpoint and cannot be matched across checkpoints as persistent identities.

## Reuse completed outputs

The context-history notebook can reuse the existing top-400 results:

```python
settings = dict(
    neurons=None,
    limit_docs=None,
    steps=None,
    batch_size=8,
    top_k=400,
    min_size=3,
    neuron_threshold=.75,
    context_threshold=.45,
    device="auto",
    encoder_device="cpu",
    reuse_final_discovery=True,
    save_embeddings=False,
)

history, contexts, fixed, retention = run_context_history(
    DISCOVERY_DIR,
    OUTPUT_DIR,
    **settings
)
```

Set `reuse_final_discovery=False` to recompute discovery positions for the final checkpoint from the frozen JSONL dataset.

## Output files

Under `context_history/`:

- `run_config.json`
- `history.csv`
- `contexts.csv`
- `fixed_contexts.csv`
- `context_retention.csv`
- `embeddings_step*/` only when `save_embeddings=True`

Under `discovery_top400/polysemanticity_clustering/`:

- `cluster_summary.csv`
- `clustered_contexts.parquet`
- `clustering_config.json`
- Per-neuron distance and linkage arrays

## Environment

No model training is required. Internet access is needed for Hugging Face model and Pile downloads.

The package supports Python 3.10 or later. For a local environment:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e . scipy scikit-learn sentence-transformers ipykernel pytest
```

Colab installs the package in the notebooks. Full reproduction requires substantial Drive and Hugging Face cache space.

## Reproducibility

Record the repository revision and runtime versions:

```bash
git rev-parse HEAD
python --version
python -m pip freeze > requirements-run.txt
python -c "import torch; print(torch.__version__); print('CUDA:', torch.cuda.is_available())"
```

Preserve the frozen discovery dataset and its manifest together with `run_config.json` and all output CSV files.

## References

- [Neural Networks Are Already Clean](https://already-clean.goodfire.com/)
- [From Tokens to Semantics: The Emergence and Stabilization of Polysemanticity in Language Models](https://github.com/sharvillimaye/from-tokens-to-semantics)
- [Pythia: A Suite for Analyzing Large Language Models Across Training and Scaling](https://arxiv.org/abs/2304.01373)
- [The Pile: An 800GB Dataset of Diverse Text for Language Modeling](https://arxiv.org/abs/2101.00027)
- [MiniLM sentence embedding model](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)
