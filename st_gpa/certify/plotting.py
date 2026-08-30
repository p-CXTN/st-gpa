"""Minimal plotting for certificate results.

A single helper to visualise the certified-accuracy curves collected by
:class:`~st_gpa.certify.CertificateCollector`: one line per round, certified
accuracy against the poisoning budget. This is deliberately the only plotting in
the library — bespoke paper figures are produced separately.
"""

from __future__ import annotations


def _average_curve(runs):
    """Mean curve over repeated runs, zero-padded to the longest (as in the
    collector's clean-accuracy aggregation)."""
    max_len = max(len(r) for r in runs)
    padded = [list(r) + [0.0] * (max_len - len(r)) for r in runs]
    n = len(padded)
    return [sum(run[i] for run in padded) / n for i in range(max_len)]


def plot_certified_accuracy(collector, title=None, keys=None, ax=None,
                            as_percent=True, marker="o"):
    """Plot certified-accuracy curves from a :class:`CertificateCollector`.

    One line per certificate group: the x-axis is the poisoning budget (number of
    adversarial perturbations) and the y-axis the fraction of test nodes still
    provably correct, so budget 0 is the clean accuracy. Groups with repeated runs
    are averaged.

    Parameters
    ----------
    collector : CertificateCollector
        Source of the certified-accuracy curves.
    title : str, optional
        Axes title.
    keys : sequence of str, optional
        Restrict to these group descriptions, in this order. Defaults to every
        certificate group (auxiliary metrics are never plotted).
    ax : matplotlib.axes.Axes, optional
        Axes to draw on; a new figure/axes is created if omitted.
    as_percent : bool, default True
        Plot accuracy in percent rather than as a fraction.
    marker : str, default "o"
        Line marker.

    Returns
    -------
    matplotlib.axes.Axes
        The axes the curves were drawn on.
    """
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "plot_certified_accuracy requires matplotlib. Install it with "
            "`pip install matplotlib` (or the project's [notebooks] extra)."
        ) from exc

    data_lists, descriptions = collector.get_data(is_cert=True)
    groups = dict(zip(descriptions, data_lists))
    if keys is None:
        keys = descriptions
    else:
        missing = [k for k in keys if k not in groups]
        if missing:
            raise KeyError(f"no certificate group(s) named {missing}")

    if ax is None:
        _, ax = plt.subplots(figsize=(6, 4))

    scale = 100.0 if as_percent else 1.0
    for key in keys:
        curve = _average_curve(groups[key])
        ax.plot(range(len(curve)), [c * scale for c in curve], marker=marker, label=key)

    ax.set_xlabel("poisoning budget (perturbations)")
    ax.set_ylabel("certified accuracy (%)" if as_percent else "certified accuracy")
    if title:
        ax.set_title(title)
    ax.grid(True, alpha=0.3)
    ax.legend()
    return ax
