"""End-to-end ST-GPA certificate pipelines.

One function per certificate family, each running the full self-training round
sequence and collecting certified-accuracy curves:

* :func:`run_label_flipping` (LF)   — co-training + label self-training.
* :func:`run_structure` (SP)        — synthetic-edge self-training.
* :func:`run_combined` (LF & SP)    — interleaved edge + label self-training.

These are the single source of truth shared by the command-line interface
(:mod:`st_gpa.run`), the SEML reproduction drivers in ``experiments/`` and the
demo notebooks in ``examples/``. Every function builds the ensemble, trains it,
enriches its partitions over a fixed sequence of rounds, records a
certified-accuracy curve per round in a :class:`~st_gpa.certify.CertificateCollector`,
optionally saves it, and returns it for further inspection or plotting.

Edge self-training (the SP and LF&SP edge rounds) is performed by the C++
link-prediction helper. When that binary is not built, those rounds are skipped
with a warning and the pipeline continues with the original edge partitions, so
the label rounds still run on a CPU-only machine.
"""

from __future__ import annotations

import torch

from .certify import CertificateCollector, certified_accuracy_for
from .data import NODE_COUNTS, transductive_split
from .models import APPNPModel, CombinedEnsemble, GATModel, GCNModel, LabelEnsemble, StructureEnsemble

# Friendly dataset names (as used in configs) -> canonical loader keys.
_DATASET_ALIASES = {
    "coraml": "cora_ml", "cora_ml": "cora_ml",
    "cora": "cora", "citeseer": "citeseer", "pubmed": "pubmed",
}

# Backbone selection by short name.
_ARCHITECTURES = {"GCN": GCNModel, "APPNP": APPNPModel, "GAT": GATModel}


def _resolve_dataset(name: str) -> str:
    key = name.lower().replace("-", "_")
    if key not in _DATASET_ALIASES:
        raise NotImplementedError(
            f"Unknown dataset '{name}'. Supported: CoraML, Cora, CiteSeer, PubMed. "
            "Additional benchmarks are planned for a later release."
        )
    return _DATASET_ALIASES[key]


def _resolve_arch(arch: str):
    key = arch.upper()
    if key not in _ARCHITECTURES:
        raise NotImplementedError(
            f"Unknown architecture '{arch}'. Supported: {sorted(_ARCHITECTURES)}. "
            "GCNPP / NodeFormer are planned for a later release."
        )
    return _ARCHITECTURES[key]


def _build_hp(lr, wd, epochs, patience, device, no_val, val_size):
    """Assemble the per-base-classifier hyperparameter dict the trainer expects."""
    return {
        "lr": lr,
        "wd": wd,
        "epochs": epochs,
        "patience": patience,
        "device": device,
        "no_val": no_val,
        "val_size": val_size,
        "loss": torch.nn.CrossEntropyLoss(),
    }


def _log_round(verbose, tag, cert):
    if verbose:
        print(f"  [{tag}] clean acc = {cert[0] * 100:.2f}%  "
              f"(certified curve length {len(cert)})")


# ---------------------------------------------------------------- label flipping
def run_label_flipping(dataset="CoraML", k=20, arch="GCN", *, lr=0.01, wd=5e-4,
                       epochs=200, hidden=8, dropout=0.0, patience=50,
                       val_size=0.3, no_val=False, alpha=0.9, tc=20, tn=20,
                       seed=0, split_seed=12138, device="cpu", save=True,
                       output_name=None, verbose=True) -> CertificateCollector:
    """Run the label-flipping (LF) certificate pipeline.

    Rounds: (1) initial training, (2) co-training via label propagation, then
    (3) label self-training, retraining the ensemble after each enrichment. The
    returned collector holds one certified-accuracy curve per round (``w/o``,
    ``C/T``, ``C/T then S/T``) plus per-partition pseudo-label counts/accuracies.
    """
    dataset = _resolve_dataset(dataset)
    model_class = _resolve_arch(arch)
    idx_train, _, idx_test = transductive_split(NODE_COUNTS[dataset], seed=split_seed)
    hp = _build_hp(lr, wd, epochs, patience, device, no_val, val_size)

    ensemble = LabelEnsemble(dataset, k, idx_train=idx_train, hidden=hidden, seed=seed,
                             model_class=model_class, dropout=dropout, split_seed=split_seed)
    collector = CertificateCollector()

    if verbose:
        print(f"LF: {dataset} / {arch} / k={k} / seed={seed}")

    def record(tag, nr_labels, label_acc):
        cert = certified_accuracy_for(ensemble, idx_test)
        collector.collect(cert, tag)
        collector.collect(nr_labels, f"Nr. labels {tag}", is_cert=False)
        collector.collect(label_acc, f"Pseudo-label acc. {tag}", is_cert=False)
        _log_round(verbose, tag, cert)

    # Round 1 — initial training (no enrichment).
    record("w/o", *ensemble.train(hp))

    # Round 2 — co-training (label propagation).
    ensemble.labelprop(alpha=alpha, tc=tc)
    record("C/T", *ensemble.train(hp))

    # Round 3 — label self-training (high-confidence pseudo-labels).
    ensemble.self_train(tn=tn)
    record("C/T then S/T", *ensemble.train(hp))

    if save:
        name = output_name or (
            f"LF_{dataset}_{arch}_k{k}_tc{tc}_tn{tn}_hidden{hidden}_"
            f"dropout{dropout}_alpha{alpha}_seed{seed}.collection"
        )
        path = collector.save_to_file(name)
        if verbose:
            print(f"Saved {path}")
    if verbose:
        collector.print_clean_accuracy()
    return collector


# ------------------------------------------------------------ structure poisoning
def run_structure(dataset="CoraML", k=20, arch="GCN", *, lr=0.01, wd=1e-5,
                  epochs=5000, hidden=8, dropout=0.0, patience=15,
                  self_trained_size=1.0, seed=12306, split_seed=12138,
                  device="cpu", save=True, output_name=None, verbose=True,
                  binary=None) -> CertificateCollector:
    """Run the structure-poisoning (SP) certificate pipeline.

    Rounds: (1) initial training on the edge partitions, then (2) synthetic-edge
    self-training (the C++ link-prediction helper adds ``self_trained_size`` times
    the edge count and the ensemble retrains). The returned collector holds the
    ``w/o`` and ``LP`` (link-prediction) certified-accuracy curves.

    If the C++ binary is not built, the edge round is skipped with a warning and
    only the clean certificate is returned (so the pipeline runs CPU-only).
    """
    dataset = _resolve_dataset(dataset)
    model_class = _resolve_arch(arch)
    hp = _build_hp(lr, wd, epochs, patience, device, no_val=False, val_size=0.0)

    ensemble = StructureEnsemble(dataset, k, hidden=hidden, seed=seed,
                                 model_class=model_class, dropout=dropout, split_seed=split_seed)
    collector = CertificateCollector()
    idx_test = ensemble.idx_test

    if verbose:
        print(f"SP: {dataset} / {arch} / k={k} / seed={seed}")

    # Round 1 — initial training (original edge partitions).
    ensemble.train(hp)
    cert = certified_accuracy_for(ensemble, idx_test)
    collector.collect(cert, "w/o")
    _log_round(verbose, "w/o", cert)

    # Round 2 — synthetic-edge self-training (needs the C++ helper).
    target_num = int(ensemble.partition.n_edges * self_trained_size)
    try:
        ensemble.self_training(hp, target_num=target_num, binary=binary)
        cert = certified_accuracy_for(ensemble, idx_test)
        collector.collect(cert, "LP")
        _log_round(verbose, "LP", cert)
    except FileNotFoundError as exc:
        print(f"  [LP] skipped: {exc}")

    if save:
        name = output_name or (
            f"SP_{dataset}_{arch}_k{k}_eps{self_trained_size}_hidden{hidden}_"
            f"dropout{dropout}_seed{seed}.collection"
        )
        path = collector.save_to_file(name)
        if verbose:
            print(f"Saved {path}")
    if verbose:
        collector.print_clean_accuracy()
    return collector


# -------------------------------------------------------------- combined LF & SP
def run_combined(dataset="CoraML", k=20, arch="GCN", *, lr=0.01, wd=5e-4,
                 epochs=200, hidden=8, dropout=0.5, patience=200,
                 val_size=0.5, no_val=False, alpha=0.9, tc=50, tn=50,
                 epsilon=3.0, seed=394891, split_seed=12138, device="cpu",
                 save=True, output_name=None, verbose=True,
                 binary=None) -> CertificateCollector:
    """Run the combined label-flipping + structure-poisoning (LF & SP) pipeline.

    Interleaves edge and label self-training: initial training, an edge round, a
    co-training + label-self-training pass, then a second edge round and a second
    co-/self-training pass — recording a certified-accuracy curve after every
    enrichment. Edge rounds use the C++ link-prediction helper and are skipped
    with a warning if its binary is not built (the label rounds still run).
    """
    dataset = _resolve_dataset(dataset)
    model_class = _resolve_arch(arch)
    hp = _build_hp(lr, wd, epochs, patience, device, no_val, val_size)

    ensemble = CombinedEnsemble(dataset, k, idx_train=None, hidden=hidden, seed=seed,
                                model_class=model_class, dropout=dropout, split_seed=split_seed)
    collector = CertificateCollector()
    _, _, idx_test = transductive_split(NODE_COUNTS[dataset], seed=split_seed)
    target_num = int(ensemble.partition.n_edges * epsilon)

    if verbose:
        print(f"LF&SP: {dataset} / {arch} / k={k} / seed={seed}")

    def record(tag):
        cert = certified_accuracy_for(ensemble, idx_test)
        collector.collect(cert, tag)
        _log_round(verbose, tag, cert)

    def edge_self_train(tag):
        """Edge round (C++); on a missing binary, keep the current edges and skip."""
        try:
            ensemble.self_train_edges(hp, target_num=target_num, binary=binary)
            record(tag)
            return True
        except FileNotFoundError as exc:
            print(f"  [{tag}] edge self-training skipped: {exc}")
            return False

    # Round 1 — initial training (partition edges + partition labels).
    ensemble.train(hp)
    record("w/o")

    # Round 2 — first edge self-training round.
    edge_self_train("edge S/T")

    # Round 3 — co-training (label propagation over each partition's own edges).
    ensemble.labelprop(alpha=alpha, tc=tc)
    ensemble.train(hp)
    record("edge S/T + label R/W")

    # Round 4 — label self-training.
    ensemble.self_train(tn=tn)
    ensemble.train(hp)
    record("edge S/T + label R/W + label S/T")

    # Round 5 — reset edges, second edge self-training round.
    ensemble.reset_edge_partitions()
    edge_self_train("EST + LRW + LST + EST")

    # Round 6 — reset labels, second co-training round.
    ensemble.reset_training_labels()
    ensemble.labelprop(alpha=alpha, tc=tc)
    ensemble.train(hp)
    record("EST + LRW + LST + EST + LRW")

    # Round 7 — second label self-training round.
    ensemble.self_train(tn=tn)
    ensemble.train(hp)
    record("EST + LRW + LST + EST + LRW + LST")

    if save:
        name = output_name or (
            f"LFSP_{dataset}_{arch}_k{k}_tc{tc}_tn{tn}_eps{epsilon}_hidden{hidden}_"
            f"dropout{dropout}_alpha{alpha}_seed{seed}.collection"
        )
        path = collector.save_to_file(name)
        if verbose:
            print(f"Saved {path}")
    if verbose:
        collector.print_clean_accuracy()
    return collector


PIPELINES = {
    "lf": run_label_flipping,
    "sp": run_structure,
    "lfsp": run_combined,
}
