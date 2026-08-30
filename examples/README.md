# Examples

Walkthrough notebooks for the three ST-GPA certificates, each running the full
self-training pipeline on CoraML and plotting certified accuracy per round:

| Notebook | Certificate |
|----------|-------------|
| [`01_label_flipping.ipynb`](01_label_flipping.ipynb) | label flipping (LF) |
| [`02_structure_poisoning.ipynb`](02_structure_poisoning.ipynb) | structure poisoning (SP) |
| [`03_combined.ipynb`](03_combined.ipynb) | combined LF & SP |

## Setup

```bash
pip install -e ".[notebooks]"      # editable install + ipykernel/seaborn
jupyter lab                        # then open a notebook
```

Each notebook runs on CPU in a couple of minutes. The structure and combined
notebooks add synthetic edges via the C++ link-prediction helper
(`tools/self_training/`); if that binary is not built, those edge rounds are
skipped with a warning and the remaining rounds still run.

## Command line

The notebooks call the same pipelines as the CLI, so for a quick run without
Jupyter:

```bash
python -m st_gpa.run lf   --dataset CoraML --k 20 --arch GCN
python -m st_gpa.run sp   --dataset CoraML --k 20 --self-trained-size 1.0
python -m st_gpa.run lfsp --dataset CoraML --k 20 --epsilon 3.0
```

See [`../experiments/`](../experiments) for the SEML sweep configurations.
