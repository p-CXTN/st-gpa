"""Aggregation of certificate results across runs.

A small container that groups certified-accuracy curves (and side metrics like
per-partition label counts) by a textual description, so repeated runs or
pipeline stages can be accumulated, summarized and persisted. Plotting lives in
the visualization layer; this module only collects, summarizes and saves.
"""

import math
import pickle
from pathlib import Path

from .. import paths


class CertificateCollector:
    """Collects named lists of results (typically certified-accuracy curves).

    Each ``description`` maps to a list of result entries plus an ``is_cert`` flag
    distinguishing certificate curves from auxiliary metrics. Repeated runs append
    to the same description so they can later be averaged.
    """

    def __init__(self):
        self.data_groups = {}

    def collect(self, data, description, is_cert=True):
        """Append ``data`` (e.g. a certified-accuracy curve) under ``description``."""
        if description not in self.data_groups:
            self.data_groups[description] = {"data": [], "is_cert": is_cert}
        elif self.data_groups[description]["is_cert"] != is_cert:
            print(f"Warning: different is_cert flag for key '{description}'. "
                  f"Keeping original {self.data_groups[description]['is_cert']}")
        self.data_groups[description]["data"].append(data)

    def remove(self, description):
        """Drop a group by description."""
        if description in self.data_groups:
            del self.data_groups[description]
        else:
            print(f"Warning: description '{description}' not found; nothing to delete.")

    def get(self, description):
        """Return ``(data_list, is_cert)`` for ``description`` (or ``(None, None)``)."""
        if description in self.data_groups:
            info = self.data_groups[description]
            return info["data"], info["is_cert"]
        print(f"Warning: no data found for description '{description}'")
        return None, None

    def get_data(self, is_cert=None):
        """Return ``(list_of_data_lists, list_of_descriptions)``.

        ``is_cert`` filters to certificate groups (``True``), auxiliary groups
        (``False``), or all groups (``None``).
        """
        filtered = [
            (desc, info["data"])
            for desc, info in self.data_groups.items()
            if is_cert is None or info["is_cert"] == is_cert
        ]
        if not filtered:
            return [], []
        descriptions, data_lists = zip(*filtered)
        return list(data_lists), list(descriptions)

    def incorporate_from(self, other, description, new_description=None):
        """Copy every entry of ``description`` from another collector."""
        for entry in other.get(description)[0]:
            self.collect(entry, new_description if new_description is not None else description)

    def incorporate_all(self, other):
        """Copy every group from another collector."""
        for description in other.get_data()[1]:
            self.incorporate_from(other, description)

    def clean_accuracy(self, is_cert=None):
        """Return ``{description: (mean, std)}`` of the clean accuracy (budget 0).

        ``is_cert`` filters to certificate groups (``True``), auxiliary groups
        (``False``) or all groups (``None``, the default). Runs of unequal length
        are zero-padded to the longest before averaging, matching how the
        certified-accuracy curves are aggregated.
        """
        summary = {}
        for desc, info in self.data_groups.items():
            if is_cert is not None and info["is_cert"] != is_cert:
                continue
            runs = info["data"]
            if not runs:
                continue
            max_len = max(len(r) for r in runs)
            padded = [list(r) + [0] * (max_len - len(r)) for r in runs]
            n = len(padded)
            first = [r[0] for r in padded]
            mean = sum(first) / n
            var = sum((x - mean) ** 2 for x in first) / n
            summary[desc] = (mean, math.sqrt(var))
        return summary

    def print_clean_accuracy(self):
        """Print a small aligned table of clean accuracy mean/std (in percent).

        Only certificate groups are shown; auxiliary metrics (e.g. per-partition
        label counts) are not accuracies and would distort the table.
        """
        summary = self.clean_accuracy(is_cert=True)
        descriptions = list(summary.keys())
        avg = [f"{summary[d][0] * 100:.2f}" for d in descriptions]
        std = [f"{summary[d][1] * 100:.2f}" for d in descriptions]
        widths = [max(len(descriptions[i]), len(avg[i]), len(std[i])) for i in range(len(descriptions))]

        header = " | ".join(d.ljust(widths[i]) for i, d in enumerate(descriptions))
        avg_row = " | ".join(avg[i].rjust(widths[i]) for i in range(len(avg)))
        std_row = " | ".join(std[i].rjust(widths[i]) for i in range(len(std)))
        print("_" * len(header))
        print(header)
        print(avg_row)
        print(std_row)
        print("_" * len(header))

    def save_to_file(self, filename):
        """Pickle the collected groups. Relative names resolve under the output dir."""
        path = Path(filename)
        if not path.is_absolute():
            paths.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
            path = paths.OUTPUT_DIR / filename
        with open(path, "wb") as f:
            pickle.dump(self.data_groups, f)
        return path

    def load_from_file(self, filename):
        """Load collected groups previously written by :meth:`save_to_file`."""
        path = Path(filename)
        if not path.is_absolute():
            path = paths.OUTPUT_DIR / filename
        if not path.exists():
            raise FileNotFoundError(f"No saved collection at {path}")
        with open(path, "rb") as f:
            self.data_groups = pickle.load(f)
        return path
