"""Deep-Partition-Aggregation certificate: per-node robustness radii.

ST-GPA aggregates ``k`` base classifiers (one per partition) by majority vote.
Because each adversarial change (a flipped label, an inserted/deleted edge) can
corrupt only the partitions it falls into, the gap between the winning vote count
and the runner-up bounds how many base classifiers an adversary must flip to
change the ensemble's prediction — i.e. a certified robustness radius per node.
"""

import torch

from ..models import majority_vote


def certified_radii(predictions: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Per-node certified radius in units of base-classifier votes.

    Parameters
    ----------
    predictions : torch.Tensor
        ``[k, n_nodes]`` base-classifier predictions (row ``i`` is partition ``i``).
    labels : torch.Tensor
        ``[n_nodes]`` true labels.

    Returns
    -------
    torch.Tensor
        ``[n_nodes]`` int radii. A node already misclassified by the ensemble vote
        gets ``-1`` (no robustness). Otherwise the radius is the winner-vs-runner-up
        vote margin, adjusted by one for the smaller-label tie-break that
        :func:`majority_vote` applies (a node can also be certified by votes that
        would have to *overtake* it, not merely tie it).
    """
    n_nodes = predictions.shape[1]
    radii = torch.zeros(n_nodes, dtype=torch.int)
    ensemble = majority_vote(predictions)

    for i in range(n_nodes):
        if ensemble[i] != labels[i]:
            radii[i] = -1
            continue

        value, counts = torch.unique(predictions[:, i], return_counts=True)
        if len(counts) == 1:
            # Unanimous: an adversary must overtake the single class. The smaller
            # label wins ties, so class 0 needs one extra vote to be dislodged.
            radii[i] = counts[0].item() + (1 if value[0] == 0 else 0)
        else:
            sorted_counts, sorted_indices = torch.sort(counts, descending=True)
            margin = sorted_counts[0].item() - sorted_counts[1].item()
            tie_break = 1 if value[sorted_indices[1]] > value[sorted_indices[0]] else 0
            radii[i] = margin + tie_break

    return radii


def certified_accuracy(radii: torch.Tensor, idx_test, n_partitions: int, d: int = 1):
    """Certified accuracy at increasing poisoning budgets over the test nodes.

    For each budget ``p`` (``0 .. n_partitions-1``), returns the fraction of test
    nodes whose certified radius exceeds ``2 * d * p``, where ``d`` is the number of
    partitions a single adversarial change can corrupt (1 for label flipping and for
    edge partitioning). Budget 0 is the clean accuracy. The list is truncated once
    the certified accuracy falls below ``1e-3``.
    """
    radii = radii[idx_test]
    accuracies = []
    for perturb in range(n_partitions):
        accuracy = (radii > perturb * 2 * d).float().mean().item()
        accuracies.append(accuracy)
        if accuracy < 1e-3:
            break
    return accuracies


def certified_accuracy_for(ensemble, idx_test, d: int = 1):
    """Convenience wrapper: certified accuracy for a trained ensemble.

    Uses the ensemble's stored base predictions and true labels (any of the
    :mod:`st_gpa.models` ensembles), so call :meth:`train` first.
    """
    radii = certified_radii(ensemble.predictions, ensemble.labels)
    return certified_accuracy(radii, idx_test, ensemble.k, d=d)
