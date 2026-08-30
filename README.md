# ST-GPA: deep Self-Training Graph Partition Aggregation

Code for **"Certifying Graph Neural Networks Against Label and Structure Poisoning"**
(Lukas Gosch\*, Xichuan Chen\*, Yan Scholten\*, Stephan Günnemann; ICML 2026).

> **Scope.** v1 covers the core method and the main-table datasets (Cora-ML, Cora,
> CiteSeer, PubMed). Additional benchmarks and architectures from the paper are
> planned for a later release.

## Overview

Certified robustness against *poisoning* (training-time manipulation) is well studied
for image data via **partition-and-aggregate** schemes (e.g. Deep Partition Aggregation):
the training set is split into disjoint partitions, a base classifier is trained per
partition, and predictions are aggregated by majority vote — yielding a provable
certificate on how many poisoned training samples the prediction can tolerate.

Applied naively to graphs, this **fails**: node labels and graph structure are too
**sparse**, so each partition lacks the signal to train a useful base classifier, giving
weak label certificates and vacuous structure certificates.

**ST-GPA** overcomes this by enriching each sparse partition with self-trained synthetic
data before aggregation:

- **Labels (§5.1)** — **co-training** (label propagation / Par-walks) and **self-training**
  (high-confidence pseudo-labels) expand each partition's labeled set.
- **Structure (§5.2)** — **link prediction** adds synthetic edges to densify each sparsely
  connected subgraph.

The method is architecture-agnostic (GCN, GAT, APPNP), scales to many partitions, and
certifies against **label flipping (LF)**, **structure poisoning (SP)**, and their
combination (LF & SP).

## Datasets

Main results (v1): **Cora-ML** and the Planetoid datasets **Cora, CiteSeer, PubMed**
(30% training labels). Preprocessed inputs ship in [`data/`](data/) as `.npz` and are
tracked in git. Additional benchmarks from the paper — Wiki-CS, ogbn-arxiv,
Amazon-Photo/Computers — are planned for a later pass.

## Installation

We provide the list of packages and versions tested in our own experiments in `packages.txt`. If you are new and want to run the demos ASAP, check out the following steps for a quick environment setup: 


Python 3.10–3.13 (anything compatible with the current PyTorch Geometric works).

```bash
# create an environment (venv or conda)
python -m venv venv && source venv/bin/activate
# or:  conda create -n st_gpa python=3.11 && conda activate st_gpa

# PyTorch — pick CPU or CUDA to match your machine
pip install torch --index-url https://download.pytorch.org/whl/cpu
# pip install torch --index-url https://download.pytorch.org/whl/cu129

# PyG sparse companions — match the torch build above (here: torch 2.9 CPU)
pip install pyg_lib torch_scatter torch_sparse torch_cluster torch_spline_conv \
    -f https://data.pyg.org/whl/torch-2.9.0+cpu.html

# this package + its Python dependencies
pip install -e .
# optional extras:
pip install -e ".[notebooks]"     # ipykernel, seaborn for the demo notebooks
pip install -e ".[experiments]"   # seml, wandb for the full reproduction path
```

### Link prediction helper (C++)

The structure and combined certificates generate synthetic edges with a small **C++
link-prediction** helper (a pure-CPU task that is much faster in C++). Build it with
CMake (a C++17 compiler is required; OpenMP is used if available, otherwise it builds
single-threaded):

```bash
cmake -S tools/self_training -B tools/self_training/build
cmake --build tools/self_training/build
```

This produces the binary the Python pipeline looks for at
`tools/self_training/build/app` (`app.exe` on Windows). To use a binary built
elsewhere, point `ST_GPA_LINKPRED_BIN` at it. Without the helper the `lf` certificate
still runs in full; the `sp` and `lfsp` pipelines simply skip the synthetic-edge round.

## Getting started

Run a full certificate pipeline from the command line — train the ensemble over its
self-training rounds and print the certified accuracy per round:

```bash
python -m st_gpa.run lf   --dataset CoraML --k 20 --arch GCN          # label flipping
python -m st_gpa.run sp   --dataset CoraML --k 20 --self-trained-size 1.0   # structure
python -m st_gpa.run lfsp --dataset CoraML --k 20 --epsilon 3.0       # combined LF & SP
```

`python -m st_gpa.run --help` (and `<lf|sp|lfsp> --help`) lists every hyperparameter.
Results are saved as `.collection` files under `outputs/` (gitignored); pass `--no-save`
to skip. The same pipelines are also exposed as functions in `st_gpa.pipelines`.

### Notebooks

Three CPU-friendly walkthroughs under [`examples/`](examples/) explain and run one
certificate each — **label flipping (LF)**, **structure poisoning (SP)**, and **both
(LF & SP)** — and plot certified accuracy per round:

```bash
pip install -e ".[notebooks]" && jupyter lab    # then open examples/01_label_flipping.ipynb
```

## Reproducing the paper

The full experiments run via [SEML](https://github.com/TUM-DAML/seml) on Slurm; a
sweep config per certificate lives under [`config/`](config/) (partition counts set to
those reported in the paper). SEML also offers a `--local` flag to run without a cluster
— see [`experiments/README.md`](experiments/README.md) for setup (the tracking-database
credentials are read from your local SEML config and are never committed). Curves are
aggregated by the `CertificateCollector` class (see `st_gpa/certify/`) and saved as
`.collection` files under `outputs/` (gitignored).

## Repository layout

```
st_gpa/        library: data, models, training, certify, pipelines, run (CLI), paths
config/        SEML sweep configs (label / structure / label_and_structure)
experiments/   parametrized SEML entry point (reproduction path)
examples/      three CPU-friendly walkthroughs (LF, SP, LF & SP)
tools/         C++ link-prediction helper for synthetic edge generation
data/          curated preprocessed datasets (.npz, tracked in git)
```

## Citation

```bibtex
@inproceedings{gosch2026stgpa,
  title     = {Certifying Graph Neural Networks Against Label and Structure Poisoning},
  author    = {Gosch, Lukas and Chen, Xichuan and Scholten, Yan and G{\"u}nnemann, Stephan},
  booktitle = {International Conference on Machine Learning (ICML)},
  year      = {2026},
}
```

## License

Released under the [MIT License](LICENSE).
