"""SEML entry point for the ST-GPA certificate experiments.

A single parametrized driver: the ``certificate`` config field selects the
pipeline (``lf`` / ``sp`` / ``lfsp``) and the ``hparams`` block is translated into
the corresponding :mod:`st_gpa.pipelines` call (see :mod:`experiments._runner`).
Add and run a config from the repository root::

    seml label_ct_st_w_labelprop add config/label/CT_ST_w_labelprop.yaml
    seml label_ct_st_w_labelprop start --local   # drop --local to submit to Slurm

The result stores the certified-accuracy curve per round and the clean accuracy,
which SEML persists to its MongoDB tracking database (credentials are read from
your local SEML config and are never committed). See ``experiments/README.md``.
"""

import time

import seml

from experiments._runner import run_repeated

ex = seml.Experiment()


@ex.automain
def run(certificate: str, hparams: dict):
    start = time.time()
    collector = run_repeated(certificate, hparams)
    elapsed = time.time() - start

    collector.print_clean_accuracy()
    certs, descriptions = collector.get_data(is_cert=True)
    return {
        "clean_accuracy": collector.clean_accuracy(is_cert=True),
        "certificates": {desc: curve for desc, curve in zip(descriptions, certs)},
        "time": elapsed,
    }
