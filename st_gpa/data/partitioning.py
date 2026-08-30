"""Graph partitioning for ST-GPA poisoning certificates.

Two strategies, one per certificate family, sharing a common loader/split base:

* :class:`StructurePartition` assigns each **edge** to a partition (structure
  poisoning, SP). Sparse partitions are later enriched with synthetic edges via a
  C++ *link-prediction* helper.
* :class:`LabelPartition` assigns each labeled **node** to a partition (label
  flipping, LF). Sparse partitions are later enriched with **co-training**
  (label propagation) and **self-training** (high-confidence pseudo-labels).

In both cases the partition of an element is a deterministic md5 hash of node
features modulo ``k`` — independent of the labels/edges an adversary may poison,
which is what makes the partition-and-aggregate certificate valid. Edge generation
for the structure certificate is performed by the C++ link-prediction helper.
"""

from __future__ import annotations

import os
import subprocess
import ast
from pathlib import Path
from typing import Optional, Sequence, Union

import numpy as np
import torch

from .. import paths
from .datasets import (
    NODE_COUNTS,
    load_dataset,
    md5_hash_pair,
    md5_hash_single,
    transductive_split,
)

Device = Union[int, str, torch.device]
Indices = Optional[Sequence[np.ndarray]]


class _PartitionedGraph:
    """Shared base: load a dataset and hold a transductive train/val/test split."""

    def __init__(self, name: str, n_partitions: int, data_dir=None,
                 device: Device = "cpu", indices: Indices = None, split_seed: int = 12138):
        (self.features, self.adj, self.labels,
         self.n_nodes, self.n_features, self.n_classes) = load_dataset(name, data_dir, device)
        self.name = name
        self.device = device
        self.k = n_partitions

        row, col, _ = self.adj.coo()
        self.edges = torch.stack((row, col)).to(device)  # 2 x (directed edge count)
        self.n_edges = self.edges.shape[1]

        if indices is None:
            self.idx_train, self.idx_val, self.idx_test = transductive_split(
                NODE_COUNTS[name.lower()], seed=split_seed
            )
        else:
            self.idx_train, self.idx_val, self.idx_test = indices


class StructurePartition(_PartitionedGraph):
    """Edge partitioning for the structure-poisoning (SP) certificate.

    Each undirected edge ``(u, v)`` is assigned to partition
    ``md5_hash_pair(x_u, x_v) % k`` and stored in both directions. Synthetic edges
    produced by the C++ link-prediction helper are tracked separately so they can be
    reset between rounds.
    """

    def __init__(self, name: str, n_partitions: int, data_dir=None, device: Device = "cpu",
                 indices: Indices = None, split_seed: int = 12138):
        super().__init__(name, n_partitions, data_dir, device, indices, split_seed)
        self._edge_hash_cache: dict = {}
        self.original_partitions = None
        self.edge_partitions = None
        self._build_partitions()

        # Synthetic-edge (link-prediction) bookkeeping.
        self.self_trained_edges = [torch.empty((2, 0), dtype=torch.long, device=device)
                                   for _ in range(self.k)]
        self.self_trained_size = [0 for _ in range(self.k)]

    def _build_partitions(self):
        partition_lists = [[] for _ in range(self.k)]
        # The preprocessed adjacency is symmetric, so self.edges already holds both
        # directions (u, v) and (v, u) of every undirected edge. Each directed edge
        # is appended once to the partition chosen by the md5 hash of its endpoints
        # (canonicalized to u<=v so both directions land in the same partition), so
        # every partition is a valid undirected edge_index — each direction listed
        # exactly once. The hash is cached per undirected edge.
        for u, v in self.edges.t().tolist():
            a, b = (u, v) if u <= v else (v, u)
            h = self._edge_hash_cache.get((a, b))
            if h is None:
                h = md5_hash_pair(self.features[a], self.features[b])
                self._edge_hash_cache[(a, b)] = h
            partition_lists[h % self.k].append([u, v])

        self.edge_partitions = [
            torch.tensor(pl, dtype=torch.long, device=self.device).t()
            if pl else torch.empty((2, 0), dtype=torch.long, device=self.device)
            for pl in partition_lists
        ]
        self.original_partitions = [p.clone() for p in self.edge_partitions]

    def get_partition(self, idx: int) -> torch.Tensor:
        return self.edge_partitions[idx]

    def reset_self_training(self):
        """Drop all synthetic edges, restoring the original partitions."""
        self.edge_partitions = [p.clone() for p in self.original_partitions]
        self.self_trained_edges = [torch.empty((2, 0), dtype=torch.long, device=self.device)
                                   for _ in range(self.k)]
        self.self_trained_size = [0 for _ in range(self.k)]

    def add_synthetic_edges(self, idx: int, new_edges: torch.Tensor):
        """Append link-predicted ``new_edges`` (shape ``[2, n]``) to partition ``idx``.

        Updates the partition's edge set and its self-trained-edge count. ``new_edges``
        is expected to already contain both directions of each synthetic edge.
        """
        new_edges = new_edges.to(self.device)
        self.self_trained_edges[idx] = torch.cat((self.self_trained_edges[idx], new_edges), dim=1)
        self.self_trained_size[idx] = self.self_trained_edges[idx].shape[1] // 2
        self.edge_partitions[idx] = torch.cat(
            (self.original_partitions[idx], self.self_trained_edges[idx]), dim=1
        )

    # ------------------------------------------------------------------ link prediction
    @staticmethod
    def _resolve_binary(binary: Union[str, Path, None]) -> Path:
        if binary is not None:
            return Path(binary)
        env = os.environ.get("ST_GPA_LINKPRED_BIN")
        if env:
            return Path(env)
        exe = "app.exe" if os.name == "nt" else "app"
        return paths.REPO_ROOT / "tools" / "self_training" / "build" / exe

    def link_predict_omp(self, scores_file: Union[str, Path], target_num: Optional[int] = None,
                         binary: Union[str, Path, None] = None):
        """Generate synthetic edges per partition with the C++ link-prediction tool.

        ``scores_file`` is written by the ensemble (per-partition class-wise softmax
        scores). For each partition the C++ ``app`` binary is invoked and the resulting
        edges are added via :meth:`add_synthetic_edges`. Training is *not* performed
        here (it is driven by the ensemble).

        Requires the C++ helper to be built (see README); raises ``FileNotFoundError``
        otherwise.
        """
        binary = self._resolve_binary(binary)
        if not binary.exists():
            raise FileNotFoundError(
                f"Link-prediction binary not found at {binary}. Build it (see README) or set "
                "ST_GPA_LINKPRED_BIN. Edge generation requires the C++ helper."
            )
        if target_num is None:
            target_num = self.n_edges

        scores_file = str(scores_file)
        for idx in range(self.k):
            subprocess.run([str(binary), scores_file, str(int(target_num)), str(idx)],
                           check=True, text=True, capture_output=True)
            out_file = f"{scores_file}{idx}.new.txt"
            with open(out_file, "r") as f:
                line = f.readline().strip()
            if line:
                edge_list = [ast.literal_eval(tok) for tok in line.split()]
                self.add_synthetic_edges(idx, torch.tensor(edge_list, dtype=torch.long).t())
            os.remove(out_file)


class LabelPartition(_PartitionedGraph):
    """Label partitioning for the label-flipping (LF) certificate.

    Each labeled (training) node is assigned to partition
    ``md5_hash_single(x_i) % k``. Each partition keeps ``current_labels`` (true labels
    on its own nodes, ``-1`` elsewhere) which is expanded by :meth:`labelprop`
    (co-training) and :meth:`self_train_labels_fixed_nr` (self-training).
    """

    def __init__(self, name: str, n_partitions: int, idx_train: Optional[np.ndarray] = None,
                 data_dir=None, device: Device = "cpu", indices: Indices = None,
                 split_seed: int = 12138):
        super().__init__(name, n_partitions, data_dir, device, indices, split_seed)
        self._idx_train = self.idx_train if idx_train is None else idx_train

        self.train_label_partitions = None
        self.train_label_original_partitions = None
        self.current_labels = None
        self.reset_training_labels(self._idx_train)

    def partition_labels(self, idx_train) -> list:
        partitions = [[] for _ in range(self.k)]
        for item in idx_train:
            h = md5_hash_single(self.features[int(item)])
            partitions[h % self.k].append(int(item))
        return [torch.tensor(p, dtype=torch.long) for p in partitions]

    def reset_training_labels(self, idx_train=None):
        """(Re)build the label partitions and reset ``current_labels`` to true labels."""
        if idx_train is not None:
            self._idx_train = idx_train
        self.train_label_partitions = self.partition_labels(self._idx_train)
        self.train_label_original_partitions = self.partition_labels(self._idx_train)

        true_per_partition = [self.labels[self.train_label_original_partitions[p]].cpu()
                              for p in range(self.k)]
        self.current_labels = [-torch.ones_like(self.labels, device="cpu") for _ in range(self.k)]
        for idx in range(self.k):
            self.current_labels[idx][self.train_label_partitions[idx]] = true_per_partition[idx]

    def labelprop(self, alpha: float = 0.9, tc: int = 50, max_iter: int = 100):
        """Co-training: expand each partition's labels by label propagation.

        Adds the top ``tc`` highest-scoring unlabeled nodes per class to each
        partition's labeled set (and to ``current_labels``).
        """
        n_nodes = self.n_nodes
        edges = self.edges
        device = edges.device

        values = torch.ones(edges.shape[1], device=device, dtype=torch.float32)
        A = torch.sparse_coo_tensor(edges, values, (n_nodes, n_nodes), device=device).coalesce()

        degrees = torch.sparse.sum(A, dim=1).to_dense()
        deg_inv_sqrt = degrees.pow(-0.5)
        deg_inv_sqrt[deg_inv_sqrt == float("inf")] = 0
        row, col = A.indices()
        norm_values = A.values() * deg_inv_sqrt[row] * deg_inv_sqrt[col]
        S = torch.sparse_coo_tensor(A.indices(), norm_values, (n_nodes, n_nodes), device=device)

        for partition_idx in range(self.k):
            train_indices = self.train_label_partitions[partition_idx].cpu()
            current_labels = self.current_labels[partition_idx]

            Y = torch.zeros((n_nodes, self.n_classes), device=device, dtype=torch.float32)
            for idx in train_indices:
                lbl = current_labels[idx].item()
                if lbl >= 0:
                    Y[idx, lbl] = 1.0

            F = Y.clone()
            for _ in range(max_iter):
                F_new = (1 - alpha) * Y + alpha * torch.sparse.mm(S, F)
                if torch.norm(F_new - F) < 1e-6:
                    break
                F = F_new

            F_cpu = F.cpu().numpy()
            train_dict = {int(idx.item()): int(current_labels[idx].item()) for idx in train_indices}
            for cls in range(self.n_classes):
                added = 0
                for node_idx in np.argsort(F_cpu[:, cls])[::-1]:
                    node_idx = int(node_idx)
                    if node_idx in train_dict:
                        continue
                    train_dict[node_idx] = cls
                    self.current_labels[partition_idx][node_idx] = cls
                    added += 1
                    if added >= tc:
                        break
            self.train_label_partitions[partition_idx] = torch.tensor(
                list(train_dict.keys()), dtype=torch.long
            )

    def self_train_labels_fixed_nr(self, scores: torch.Tensor, predictions: torch.Tensor,
                                   tn: int = 50):
        """Self-training: add the top ``tn`` highest-confidence pseudo-labels per class.

        ``scores`` and ``predictions`` are ``[k, n_nodes]`` tensors produced by the
        ensemble's base classifiers. Resets ``current_labels`` to original true labels
        plus the selected pseudo-labels.
        """
        self.current_labels = [-torch.ones_like(self.labels, device="cpu") for _ in range(self.k)]
        true_per_partition = [self.labels[self.train_label_original_partitions[p]].cpu()
                              for p in range(self.k)]

        mask = torch.zeros_like(scores, dtype=torch.bool)
        for p in range(self.k):
            for cls in torch.unique(predictions[p]):
                class_indices = (predictions[p] == cls).nonzero(as_tuple=True)[0]
                class_scores = scores[p, class_indices]
                top_tn = min(tn, class_scores.size(0))
                top_in_class = torch.topk(class_scores, top_tn).indices
                mask[p, class_indices[top_in_class]] = True

        for idx in range(self.k):
            self.current_labels[idx][mask[idx]] = predictions[idx, mask[idx]].cpu()
            self.current_labels[idx][self.train_label_original_partitions[idx]] = true_per_partition[idx]
            new_indices = torch.nonzero(mask[idx], as_tuple=True)[0]
            extended = torch.cat([new_indices.cpu(), self.train_label_original_partitions[idx]])
            self.train_label_partitions[idx] = torch.unique(extended)
