"""Bridge from config hyperparameters to the certificate pipelines.

The SEML configs use the paper's vocabulary (``t`` pseudo-labels per class,
``epsilon`` synthetic-edge folds, ``alpha`` propagation teleport, ``repetition``
initialisation seeds, ``rounds``). This module translates that flat ``hparams``
block into keyword arguments for the matching :mod:`st_gpa.pipelines` function and
runs it once per repetition, accumulating the certified-accuracy curves in a
single :class:`~st_gpa.certify.CertificateCollector` so they can be averaged.

Kept free of SEML so it can be unit-tested; :mod:`experiments.main` is the thin
SEML entry point on top of it.
"""

from __future__ import annotations

import inspect
import random

from st_gpa.certify import CertificateCollector
from st_gpa.pipelines import PIPELINES

# hparams names that match the pipeline keyword arguments directly.
_PASSTHROUGH = ("dataset", "arch", "k", "lr", "wd", "epochs", "hidden",
                "dropout", "patience", "no_val", "val_size", "alpha")


def pipeline_kwargs(func, hparams: dict) -> dict:
    """Translate ``hparams`` into the keyword arguments ``func`` accepts.

    ``t`` becomes both ``tc`` and ``tn`` (one count for co- and self-training);
    ``epsilon`` maps to ``self_trained_size`` (structure) or ``epsilon``
    (combined). Names the target pipeline does not accept are dropped, so one
    ``hparams`` block serves every certificate.
    """
    candidate = {key: hparams[key] for key in _PASSTHROUGH if key in hparams}
    if "t" in hparams:
        candidate["tc"] = candidate["tn"] = hparams["t"]
    if "epsilon" in hparams:
        candidate["epsilon"] = hparams["epsilon"]          # combined pipeline
        candidate["self_trained_size"] = hparams["epsilon"]  # structure pipeline
    accepted = inspect.signature(func).parameters
    return {k: v for k, v in candidate.items() if k in accepted}


def run_seeds(base_seed, repetition) -> list:
    """The per-run model seeds for a sweep, drawn deterministically from ``base_seed``.

    Seeds are drawn with Python's ``random`` (``randint(0, 2**32)`` from a generator
    seeded by ``base_seed``), so every sweep is fully reproducible and uses the fixed
    seeds reported for the paper. Base seed ``123456`` with ``repetition`` ``3`` gives
    ``[3410457496, 330924253, 1153299222]``.
    """
    rng = random.Random(int(base_seed))
    return [rng.randint(0, 2 ** 32) for _ in range(int(repetition))]


def run_repeated(certificate: str, hparams: dict, save: bool = True) -> CertificateCollector:
    """Run a pipeline once per fixed seed and collect every run's curves.

    The per-run model seeds come from :func:`run_seeds` (derived from
    ``hparams['seed']`` and ``hparams['repetition']``), and the per-run
    certified-accuracy curves are accumulated under the same tags for averaging.
    """
    if certificate not in PIPELINES:
        raise KeyError(f"unknown certificate '{certificate}'; choose from {sorted(PIPELINES)}")
    func = PIPELINES[certificate]
    if certificate == "lfsp" and int(hparams.get("rounds", 2)) != 2:
        raise NotImplementedError(
            "the combined pipeline performs exactly 2 self-training rounds (rounds=2)"
        )

    kwargs = pipeline_kwargs(func, hparams)
    master = CertificateCollector()
    for seed in run_seeds(hparams.get("seed", 0), hparams.get("repetition", 1)):
        collector = func(seed=seed, save=False, verbose=False, **kwargs)
        for desc in collector.get_data(is_cert=True)[1]:
            for curve in collector.get(desc)[0]:
                master.collect(curve, desc)

    if save:
        name = (f"{certificate.upper()}_{hparams.get('dataset', 'data')}_"
                f"{hparams.get('arch', 'GCN')}_k{hparams.get('k', 'NA')}_"
                f"seed{hparams.get('seed', 0)}.collection")
        master.save_to_file(name)
    return master
