"""Command-line entry point for the ST-GPA certificate pipelines.

Run a single certificate end-to-end on one of the bundled datasets::

    python -m st_gpa.run lf   --dataset CoraML --k 20 --arch GCN
    python -m st_gpa.run sp   --dataset CoraML --k 20 --self-trained-size 1.0
    python -m st_gpa.run lfsp --dataset CoraML --k 20 --epsilon 3.0

Each subcommand maps onto the matching function in :mod:`st_gpa.pipelines`,
trains the ensemble over its self-training rounds, prints the clean-accuracy
table and writes a ``.collection`` file under the output directory. The edge
self-training rounds (``sp`` and ``lfsp``) require the C++ link-prediction helper
and are skipped with a warning when its binary is not built.
"""

from __future__ import annotations

import argparse

from .pipelines import run_combined, run_label_flipping, run_structure


def _add_common(parser):
    parser.add_argument("--dataset", default="CoraML",
                        help="CoraML, Cora, CiteSeer or PubMed (default: CoraML)")
    parser.add_argument("--arch", default="GCN", choices=["GCN", "APPNP", "GAT"],
                        help="base-classifier backbone (default: GCN)")
    parser.add_argument("--k", type=int, default=20, help="number of partitions")
    parser.add_argument("--lr", type=float, default=0.01, help="learning rate")
    parser.add_argument("--wd", type=float, default=5e-4, help="weight decay")
    parser.add_argument("--epochs", type=int, default=200, help="max training epochs")
    parser.add_argument("--hidden", type=int, default=8, help="hidden channels")
    parser.add_argument("--dropout", type=float, default=0.0, help="dropout probability")
    parser.add_argument("--patience", type=int, default=50, help="early-stopping patience")
    parser.add_argument("--seed", type=int, default=0, help="model/init seed")
    parser.add_argument("--split-seed", type=int, default=12138,
                        help="seed for the transductive train/val/test split")
    parser.add_argument("--device", default="cpu", help="torch device (default: cpu)")
    parser.add_argument("--output-name", default=None,
                        help="explicit .collection filename (default: auto from hyperparameters)")
    parser.add_argument("--no-save", action="store_true", help="do not write a result file")
    parser.add_argument("--quiet", action="store_true", help="suppress per-round logging")


def _common_kwargs(args):
    return dict(
        dataset=args.dataset, k=args.k, arch=args.arch, lr=args.lr, wd=args.wd,
        epochs=args.epochs, hidden=args.hidden, dropout=args.dropout,
        patience=args.patience, seed=args.seed, split_seed=args.split_seed,
        device=args.device, save=not args.no_save, output_name=args.output_name,
        verbose=not args.quiet,
    )


def build_parser():
    parser = argparse.ArgumentParser(prog="python -m st_gpa.run", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="certificate", required=True,
                                help="certificate family to run")

    lf = sub.add_parser("lf", help="label flipping (co-training + label self-training)")
    _add_common(lf)
    lf.add_argument("--alpha", type=float, default=0.9, help="label-propagation teleport")
    lf.add_argument("--tc", type=int, default=20, help="co-trained labels per class/partition")
    lf.add_argument("--tn", type=int, default=20, help="self-trained labels per class/partition")
    lf.add_argument("--val-size", type=float, default=0.3, help="within-train validation fraction")
    lf.add_argument("--no-val", action="store_true", help="train without a validation split")

    sp = sub.add_parser("sp", help="structure poisoning (synthetic-edge self-training)")
    _add_common(sp)
    sp.set_defaults(wd=1e-5, epochs=5000, patience=15, seed=12306)
    sp.add_argument("--self-trained-size", type=float, default=1.0,
                    help="synthetic edges as a multiple of the partition edge count")
    sp.add_argument("--binary", default=None, help="path to the C++ link-prediction binary")

    lfsp = sub.add_parser("lfsp", help="combined label flipping + structure poisoning")
    _add_common(lfsp)
    lfsp.set_defaults(dropout=0.5, patience=200, seed=394891)
    lfsp.add_argument("--alpha", type=float, default=0.9, help="label-propagation teleport")
    lfsp.add_argument("--tc", type=int, default=50, help="co-trained labels per class/partition")
    lfsp.add_argument("--tn", type=int, default=50, help="self-trained labels per class/partition")
    lfsp.add_argument("--val-size", type=float, default=0.5, help="within-train validation fraction")
    lfsp.add_argument("--no-val", action="store_true", help="train without a validation split")
    lfsp.add_argument("--epsilon", type=float, default=3.0,
                      help="synthetic edges as a multiple of the graph edge count")
    lfsp.add_argument("--binary", default=None, help="path to the C++ link-prediction binary")

    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    common = _common_kwargs(args)

    if args.certificate == "lf":
        run_label_flipping(alpha=args.alpha, tc=args.tc, tn=args.tn,
                           val_size=args.val_size, no_val=args.no_val, **common)
    elif args.certificate == "sp":
        run_structure(self_trained_size=args.self_trained_size, binary=args.binary, **common)
    elif args.certificate == "lfsp":
        run_combined(alpha=args.alpha, tc=args.tc, tn=args.tn, val_size=args.val_size,
                    no_val=args.no_val, epsilon=args.epsilon, binary=args.binary, **common)


if __name__ == "__main__":
    main()
