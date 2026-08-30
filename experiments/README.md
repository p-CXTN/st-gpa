# SEML reproduction

The paper's experiments are swept with [SEML](https://github.com/TUM-DAML/seml)
(Slurm + MongoDB tracking). The sweep configurations live in the top-level
[`config/`](../config) directory, one per certificate family:

| Config | Certificate | Pipeline |
|--------|-------------|----------|
| [`config/label/CT_ST_w_labelprop.yaml`](../config/label/CT_ST_w_labelprop.yaml) | label flipping (LF) | `st_gpa.pipelines.run_label_flipping` |
| [`config/structure/LP.yaml`](../config/structure/LP.yaml) | structure poisoning (SP) | `st_gpa.pipelines.run_structure` |
| [`config/label_and_structure/LP_CT_ST.yaml`](../config/label_and_structure/LP_CT_ST.yaml) | LF & SP | `st_gpa.pipelines.run_combined` |

[`main.py`](main.py) is a single parametrized driver: the `certificate` field of
the config selects the pipeline and the `hparams` block is translated into its
keyword arguments (see [`_runner.py`](_runner.py)). The grids use the paper's
vocabulary — `k` partitions, `t` pseudo-labels per class, `epsilon` synthetic-edge
folds, `alpha` propagation teleport, `repetition` initialisation seeds — and are
set to the partition counts reported in the paper.

## Setup

```bash
pip install -e ".[experiments]"     # installs seml + wandb
seml configure                      # one-time: store YOUR MongoDB credentials locally
```

`seml configure` writes the tracking-database host/user/password to your local
SEML config (outside this repo). **No credentials are committed here**, so each
user supplies their own database.

## Run

From the repository root:

```bash
seml label_ct_st_w_labelprop add config/label/CT_ST_w_labelprop.yaml
seml label_ct_st_w_labelprop start --local          # run locally; drop --local for Slurm
```

Swap in `config/structure/LP.yaml` / `config/label_and_structure/LP_CT_ST.yaml`
(with a matching collection name) for the other certificates. Comment/uncomment
grid options to widen or narrow a sweep.

## Without a cluster

You do not need SEML to run a single configuration. The same pipelines are
exposed by the command-line interface:

```bash
python -m st_gpa.run lf   --dataset CoraML --k 20 --arch GCN
python -m st_gpa.run sp   --dataset CoraML --k 20 --self-trained-size 1.0
python -m st_gpa.run lfsp --dataset CoraML --k 20 --epsilon 3.0
```

and by the walkthrough notebooks in [`../examples/`](../examples).

## Edge self-training

The SP and LF&SP edge rounds add synthetic edges via the C++ link-prediction
helper (`tools/self_training/`). Build it first, or point `ST_GPA_LINKPRED_BIN`
at the binary. If it is not available, the edge rounds are skipped with a warning
and the remaining (label) rounds still run.
