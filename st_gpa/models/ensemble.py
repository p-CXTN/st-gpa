"""Partition ensembles that aggregate per-partition base classifiers.

ST-GPA trains one base GNN per graph partition and aggregates their per-node
votes into a certifiable prediction. This module provides the aggregation layer;
the per-partition data (which nodes/edges/labels each base classifier sees) comes
from the partition objects in :mod:`st_gpa.data`, and the training of a single
base classifier from :class:`st_gpa.training.IndividualTrainer`.
"""

import ast
import os
import subprocess
import tempfile

import numpy as np
import torch

from ..data import LabelPartition, StructurePartition, md5_hash_pair
from ..training import IndividualTrainer


def majority_vote(predictions: torch.Tensor) -> torch.Tensor:
    """Aggregate base-classifier predictions into one per-node label.

    ``predictions`` is ``[k, n_nodes]`` (row ``i`` is base classifier ``i``).
    Returns ``[n_nodes]`` via :func:`torch.mode` — a plurality vote that breaks
    ties toward the smaller label, consistent with the certificate's tie rule.
    """
    with torch.no_grad():
        return torch.mode(predictions, dim=0).values


def classwise_node_indices(predictions, scores, k, n_classes):
    """Per partition, per class: nodes predicted as that class, ranked by
    descending confidence — the ranking the C++ link-prediction tool consumes."""
    result = []
    for p in range(k):
        preds, sc = predictions[p], scores[p]
        partition = []
        for class_id in range(n_classes):
            node_idx = torch.nonzero(preds == class_id, as_tuple=False).squeeze(1)
            order = torch.argsort(sc[node_idx], descending=True)
            partition.append(node_idx[order].tolist())
        result.append(partition)
    return result


def write_scores_file(scores, classwise, path):
    """Write per-partition softmax scores and class-wise node rankings to ``path``
    in the exact text format read by the C++ link-prediction tool."""
    with open(path, "w") as f:
        f.write("Tensor self.scores:\n")
        for row in scores.cpu().numpy():
            f.write(" ".join(f"{x:.6f}" for x in row) + "\n")
        f.write("\nList of classwise_node_indices:\n")
        for p, partition in enumerate(classwise):
            f.write(f"Partition {p}:\n")
            for class_id, indices in enumerate(partition):
                f.write(f"  Class {class_id}: [{', '.join(map(str, indices))}]\n")
    return path


class LabelEnsemble:
    """Label-flipping (LF) ensemble.

    Wraps a :class:`~st_gpa.data.LabelPartition` (which assigns each labeled node
    to a partition and enriches partitions via co-/self-training) and ``k``
    per-partition :class:`~st_gpa.training.IndividualTrainer`s sharing one backbone
    class. Every base classifier sees the *full* graph but is supervised only on
    its partition's (pseudo-)labels; the base predictions are then aggregated by
    :meth:`ensemble_prediction`.

    Typical round structure: :meth:`train`, then enrich with :meth:`labelprop`
    and/or :meth:`self_train`, then :meth:`train` again.
    """

    def __init__(self, name, k, idx_train=None, hidden=8, device="cpu", seed=394891,
                 model_class=None, data_dir=None, indices=None, split_seed=12138, **model_kwargs):
        self.partition = LabelPartition(
            name, k, idx_train=idx_train, data_dir=data_dir, device=device,
            indices=indices, split_seed=split_seed,
        )
        self.k = k
        self.seed = seed
        self.device = device
        self.features = self.partition.features
        self.edges = self.partition.edges
        self.labels = self.partition.labels
        self.n_nodes = self.partition.n_nodes
        self.n_features = self.partition.n_features
        self.n_classes = self.partition.n_classes

        self.models = [
            IndividualTrainer(self.n_features, hidden, self.n_classes, seed, model_class, **model_kwargs)
            for _ in range(k)
        ]
        self.predictions = torch.zeros((k, self.n_nodes), dtype=torch.long)
        self.scores = torch.zeros((k, self.n_nodes))

    def train(self, hp):
        """Train every base classifier on its partition's current labels.

        Each base classifier is re-initialised, trained on the full graph with its
        partition's labeled nodes, then released. Per-node predictions and softmax
        confidences are stored in :attr:`predictions` / :attr:`scores`.

        Returns ``(nr_labels, label_accuracy)``: per partition, the number of
        (pseudo-)labeled training nodes and their label accuracy in percent.
        """
        nr_labels, label_accuracy = [], []
        for idx in range(self.k):
            train_idx = self.partition.train_label_partitions[idx]
            labels = self.partition.current_labels[idx]

            nr_labels.append(len(train_idx))
            true = self.labels[train_idx.cpu()].cpu()
            label_accuracy.append(
                (labels[train_idx.cpu()] == true).float().mean().item() * 100.
            )

            self.models[idx].reset_model()
            predictions, scores, *_ = self.models[idx].train(
                hp, self.features, self.edges, labels, train_idx
            )
            self.models[idx].free_model()

            self.predictions[idx, :] = predictions
            self.scores[idx, :] = scores
        return nr_labels, label_accuracy

    def ensemble_prediction(self):
        """Per-node plurality vote over the base classifiers (``[n_nodes]``)."""
        return majority_vote(self.predictions)

    # ------------------------------------------------------------- enrichment
    def labelprop(self, alpha=0.9, tc=50, max_iter=100):
        """Co-training: expand each partition's labels via label propagation."""
        self.partition.labelprop(alpha=alpha, tc=tc, max_iter=max_iter)

    def self_train(self, tn=50):
        """Self-training: add the highest-confidence pseudo-labels from the last
        :meth:`train` round (per class, per partition)."""
        self.partition.self_train_labels_fixed_nr(self.scores, self.predictions, tn=tn)


class StructureEnsemble:
    """Structure-poisoning (SP) ensemble.

    Wraps a :class:`~st_gpa.data.StructurePartition` (which assigns each edge to a
    partition and enriches partitions with synthetic edges from the C++
    link-prediction helper) and ``k`` per-partition
    :class:`~st_gpa.training.IndividualTrainer`s sharing one backbone class. Unlike
    the label ensemble, every base classifier sees only its partition's **edges**
    but the *shared* node labels and the global train/validation split; the base
    predictions are aggregated by :meth:`ensemble_prediction`.

    Typical round structure: :meth:`train`, then :meth:`self_training` (generate
    synthetic edges and retrain).
    """

    def __init__(self, name, k, hidden=8, device="cpu", seed=12306, model_class=None,
                 data_dir=None, indices=None, split_seed=12138, **model_kwargs):
        self.partition = StructurePartition(
            name, k, data_dir=data_dir, device=device, indices=indices, split_seed=split_seed,
        )
        self.k = k
        self.seed = seed
        self.device = device
        self.features = self.partition.features
        self.labels = self.partition.labels
        self.n_nodes = self.partition.n_nodes
        self.n_features = self.partition.n_features
        self.n_classes = self.partition.n_classes
        self.idx_train = self.partition.idx_train
        self.idx_val = self.partition.idx_val
        self.idx_test = self.partition.idx_test

        self.models = [
            IndividualTrainer(self.n_features, hidden, self.n_classes, seed, model_class, **model_kwargs)
            for _ in range(k)
        ]
        self.predictions = torch.zeros((k, self.n_nodes), dtype=torch.long)
        self.scores = torch.zeros((k, self.n_nodes))

    def train(self, hp):
        """Train every base classifier on its partition's edge subset.

        Each base classifier is re-initialised, trained on the full node set with
        only its partition's edges (and the shared labels / global validation set
        for early stopping), then released. Per-node predictions and softmax
        confidences are stored in :attr:`predictions` / :attr:`scores`.
        """
        for idx in range(self.k):
            self.models[idx].reset_model()
            predictions, scores, *_ = self.models[idx].train(
                hp, self.features, self.partition.edge_partitions[idx], self.labels,
                self.idx_train, idx_val=self.idx_val,
            )
            self.models[idx].free_model()
            self.predictions[idx, :] = predictions
            self.scores[idx, :] = scores

    def ensemble_prediction(self):
        """Per-node plurality vote over the base classifiers (``[n_nodes]``)."""
        return majority_vote(self.predictions)

    # ------------------------------------------------------------- enrichment
    def write_scores_file(self, path):
        """Write per-partition softmax scores and class-wise node rankings to
        ``path`` in the format read by the C++ link-prediction tool."""
        classwise = classwise_node_indices(self.predictions, self.scores, self.k, self.n_classes)
        return write_scores_file(self.scores, classwise, path)

    def self_training(self, hp, target_num=None, binary=None):
        """Generate synthetic edges from the last round's predictions, then retrain.

        Writes the class-wise score rankings, invokes the C++ link-prediction
        helper to add synthetic edges to every partition, and retrains all base
        classifiers on the enriched edge sets. Requires the C++ binary to be built
        (raises ``FileNotFoundError`` otherwise — see
        :meth:`StructurePartition.link_predict_omp`).
        """
        tmp_dir = tempfile.mkdtemp(prefix="st_gpa_struct_st_")
        scores_file = os.path.join(tmp_dir, "scores.txt")
        try:
            self.write_scores_file(scores_file)
            self.partition.link_predict_omp(scores_file, target_num=target_num, binary=binary)
        finally:
            if os.path.exists(scores_file):
                os.remove(scores_file)
            if os.path.isdir(tmp_dir) and not os.listdir(tmp_dir):
                os.rmdir(tmp_dir)
        self.train(hp)


class CombinedEnsemble:
    """Combined label-flipping + structure-poisoning (LF & SP) ensemble.

    Partitions *both* the labeled nodes (md5 of node features) and the edges (md5
    of endpoint features), so every base classifier sees only its partition's
    edges *and* its partition's (pseudo-)labels. Label enrichment runs a
    co-training label propagation over each partition's **own** edge subset (plus
    self-training); edge enrichment adds synthetic edges via the C++
    link-prediction helper.

    The node/label partitioning and label self-training are shared with the
    label-only certificate (a :class:`~st_gpa.data.LabelPartition` holds that
    state); the edge partitioning is local because here each directed edge is
    listed once (the structure-only certificate lists both directions).
    """

    def __init__(self, name, k, idx_train=None, hidden=8, device="cpu", seed=394891,
                 model_class=None, data_dir=None, indices=None, split_seed=12138, **model_kwargs):
        self.partition = LabelPartition(
            name, k, idx_train=idx_train, data_dir=data_dir, device=device,
            indices=indices, split_seed=split_seed,
        )
        self.k = k
        self.seed = seed
        self.device = device
        self.features = self.partition.features
        self.labels = self.partition.labels
        self.n_nodes = self.partition.n_nodes
        self.n_features = self.partition.n_features
        self.n_classes = self.partition.n_classes

        self.edge_original_partitions = None
        self.current_edges = None
        self.reset_edge_partitions()

        self.models = [
            IndividualTrainer(self.n_features, hidden, self.n_classes, seed, model_class, **model_kwargs)
            for _ in range(k)
        ]
        self.predictions = torch.zeros((k, self.n_nodes), dtype=torch.long)
        self.scores = torch.zeros((k, self.n_nodes))

    # ------------------------------------------------------------------ edges
    def reset_edge_partitions(self):
        """Assign each edge to a partition by the md5 hash of its endpoints'
        features, listing each directed edge once. Restores the original edge
        sets (drops any synthetic edges added by :meth:`self_train_edges`)."""
        partition_lists = [[] for _ in range(self.k)]
        cache = {}
        for u, v in self.partition.edges.t().tolist():
            a, b = (u, v) if u <= v else (v, u)
            h = cache.get((a, b))
            if h is None:
                h = md5_hash_pair(self.features[a], self.features[b])
                cache[(a, b)] = h
            partition_lists[h % self.k].append([u, v])
        self.edge_original_partitions = [
            torch.tensor(pl, dtype=torch.long, device=self.device).t()
            if pl else torch.empty((2, 0), dtype=torch.long, device=self.device)
            for pl in partition_lists
        ]
        self.current_edges = [p.clone() for p in self.edge_original_partitions]

    def reset_training_labels(self):
        """Reset the label partitions and pseudo-labels to the original true labels."""
        self.partition.reset_training_labels()

    # ------------------------------------------------------------------ train
    def train(self, hp):
        """Train every base classifier on its partition's edges and labels."""
        for idx in range(self.k):
            self.models[idx].reset_model()
            predictions, scores, *_ = self.models[idx].train(
                hp, self.features, self.current_edges[idx],
                self.partition.current_labels[idx], self.partition.train_label_partitions[idx],
            )
            self.models[idx].free_model()
            self.predictions[idx, :] = predictions
            self.scores[idx, :] = scores

    def ensemble_prediction(self):
        """Per-node plurality vote over the base classifiers (``[n_nodes]``)."""
        return majority_vote(self.predictions)

    # ------------------------------------------------------- label enrichment
    def labelprop(self, alpha=0.9, tc=50, max_iter=100):
        """Co-training: expand each partition's labels by label propagation over
        that partition's **own** edge subset.

        Per class, the highest-scoring unlabeled nodes are added (up to ``tc``),
        skipping nodes unreachable from the labeled set (propagation score ~0).
        """
        part = self.partition
        for idx in range(self.k):
            edges = self.current_edges[idx]
            device = edges.device

            indices_sym = torch.cat([edges, edges.flip(0)], dim=1)
            values = torch.ones(indices_sym.shape[1], device=device)
            A = torch.sparse_coo_tensor(indices_sym, values, (self.n_nodes, self.n_nodes),
                                        device=device).coalesce()
            degrees = torch.sparse.sum(A, dim=1).to_dense()
            deg_inv_sqrt = degrees.pow(-0.5)
            deg_inv_sqrt[deg_inv_sqrt == float("inf")] = 0
            row, col = A.indices()
            norm_values = A.values() * deg_inv_sqrt[row] * deg_inv_sqrt[col]
            S = torch.sparse_coo_tensor(A.indices(), norm_values, (self.n_nodes, self.n_nodes),
                                        device=device).coalesce()

            train_indices = part.train_label_partitions[idx].to(device)
            current_labels = part.current_labels[idx].to(device)
            valid_mask = current_labels[train_indices] >= 0
            valid_indices = train_indices[valid_mask]
            valid_labels = current_labels[valid_indices]

            Y = torch.zeros((self.n_nodes, self.n_classes), device=device, dtype=torch.float32)
            Y[valid_indices, valid_labels] = 1.0
            F = Y.clone()
            for _ in range(max_iter):
                F_new = (1 - alpha) * Y + alpha * (S @ F)
                if torch.norm(F_new - F) < 1e-6:
                    break
                F = F_new

            F_cpu = F.cpu().numpy()
            train_dict = {int(i.item()): int(current_labels[i].item()) for i in train_indices}
            for cls in range(self.n_classes):
                col_scores = F_cpu[:, cls]
                added = 0
                for node_idx in np.argsort(col_scores)[::-1]:
                    node_idx = int(node_idx)
                    if node_idx in train_dict:
                        continue
                    if col_scores[node_idx] < 1e-6:  # unreachable from labeled set
                        continue
                    train_dict[node_idx] = cls
                    part.current_labels[idx][node_idx] = cls
                    added += 1
                    if added >= tc:
                        break
            part.train_label_partitions[idx] = torch.tensor(
                list(train_dict.keys()), device=device, dtype=torch.long
            )

    def self_train(self, tn=50):
        """Self-training: add the highest-confidence pseudo-labels from the last
        :meth:`train` round (per class, per partition)."""
        self.partition.self_train_labels_fixed_nr(self.scores, self.predictions, tn=tn)

    # -------------------------------------------------------- edge enrichment
    def self_train_edges(self, hp, target_num, binary=None):
        """Generate synthetic edges from the last round's predictions, then retrain.

        Writes the class-wise score rankings, invokes the C++ link-prediction tool
        once (it emits one line of new edges per partition), appends them to each
        partition's edge set, and retrains all base classifiers. Requires the C++
        binary to be built (raises ``FileNotFoundError`` otherwise).
        """
        binary = StructurePartition._resolve_binary(binary)
        classwise = classwise_node_indices(self.predictions, self.scores, self.k, self.n_classes)
        tmp_dir = tempfile.mkdtemp(prefix="st_gpa_combined_st_")
        scores_file = os.path.join(tmp_dir, "scores.txt")
        new_file = scores_file + ".new.txt"
        try:
            write_scores_file(self.scores, classwise, scores_file)
            if not binary.exists():
                raise FileNotFoundError(
                    f"Link-prediction binary not found at {binary}. Build it (see README) or set "
                    "ST_GPA_LINKPRED_BIN. Edge generation requires the C++ helper."
                )
            subprocess.run([str(binary), scores_file, str(target_num)],
                           check=True, text=True, capture_output=True)
            with open(new_file, "r") as f:
                lines = f.readlines()
            for idx in range(self.k):
                line = lines[idx].strip() if idx < len(lines) else ""
                if line:
                    edge_list = [ast.literal_eval(tok) for tok in line.split()]
                    new_edges = torch.tensor(edge_list, dtype=torch.long).t().to(self.device)
                    self.current_edges[idx] = torch.cat((self.current_edges[idx], new_edges), dim=1)
                else:
                    self.current_edges[idx] = self.edge_original_partitions[idx].clone()
                self.models[idx].reset_model()
                predictions, scores, *_ = self.models[idx].train(
                    hp, self.features, self.current_edges[idx],
                    self.partition.current_labels[idx], self.partition.train_label_partitions[idx],
                )
                self.models[idx].free_model()
                self.predictions[idx, :] = predictions
                self.scores[idx, :] = scores
        finally:
            for fpath in (scores_file, new_file):
                if os.path.exists(fpath):
                    os.remove(fpath)
            if os.path.isdir(tmp_dir) and not os.listdir(tmp_dir):
                os.rmdir(tmp_dir)
