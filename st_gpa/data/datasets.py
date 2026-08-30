"""Loading of the preprocessed graph datasets used in ST-GPA.

The paper's main experiments use four node-classification datasets, shipped as
preprocessed ``.npz`` files under :data:`st_gpa.paths.DATA_DIR`:

    cora_ml   data/CoraML/cora_ml.npz     (Bojchevski & Günnemann, 2018)
    cora      data/Cora/cora.npz          \\
    citeseer  data/CiteSeer/citeseer.npz   > Planetoid (Yang et al., 2016)
    pubmed    data/PubMed/pubmed.npz      /

Each archive stores ``A`` (edge index, shape ``[2, num_edges]``), ``X`` (node
features) and ``y`` (integer labels). Loading applies the standard preprocessing
used throughout the paper: make the graph undirected and unweighted, drop
self-loops, and (except for Cora) restrict to the largest connected component.
The returned ``n_nodes`` / ``n_features`` are measured *after* preprocessing.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Union

import numpy as np
import scipy.sparse as sp
import torch
import torch_sparse
from sklearn.model_selection import train_test_split

from .. import paths
from .sparse_graph import SparseGraph

# Canonical dataset name -> location of its .npz, relative to the data directory.
_DATASET_FILES = {
    "cora_ml": "CoraML/cora_ml.npz",
    "cora": "Cora/cora.npz",
    "citeseer": "CiteSeer/citeseer.npz",
    "pubmed": "PubMed/pubmed.npz",
}

# Node counts after preprocessing (largest connected component). Used as a sanity
# check and as the population size for the transductive split.
NODE_COUNTS = {
    "cora_ml": 2810,
    "citeseer": 2110,
    "cora": 2708,
    "pubmed": 19717,
}

Device = Union[int, str, torch.device]


def md5_hash_pair(src: torch.Tensor, dst: torch.Tensor) -> int:
    """Deterministic hash of an (undirected) edge from its two endpoints' features.

    Used to assign each edge to a partition. Order-sensitive, so callers must
    canonicalize endpoints (e.g. ``u <= v``) before hashing.
    """
    return int(
        hashlib.md5(
            (
                '-'.join(map(str, src.flatten().tolist()))
                + '&'
                + '-'.join(map(str, dst.flatten().tolist()))
            ).encode()
        ).hexdigest()[:8],
        16,
    )


def md5_hash_single(feature: torch.Tensor) -> int:
    """Deterministic hash of a single node from its feature vector.

    Used to assign each labeled node to a partition for the label certificate.
    """
    return int(
        hashlib.md5(
            ('-'.join(map(str, feature.flatten().tolist()))).encode()
        ).hexdigest()[:8],
        16,
    )


def load_dataset(name: str = "cora_ml", data_dir: Union[str, Path, None] = None,
                 device: Device = "cpu"):
    """Load a preprocessed ``.npz`` dataset into tensors.

    Parameters
    ----------
    name
        One of ``cora_ml``, ``cora``, ``citeseer``, ``pubmed`` (case-insensitive).
    data_dir
        Directory containing the dataset subfolders. Defaults to
        :data:`st_gpa.paths.DATA_DIR`.
    device
        Torch device for the returned tensors.

    Returns
    -------
    tuple
        ``(attr, adj, labels, n_nodes, n_features, n_classes)`` where ``attr`` is a
        dense ``FloatTensor`` ``[n_nodes, n_features]``, ``adj`` a coalesced
        ``torch_sparse.SparseTensor`` and ``labels`` a ``LongTensor``. ``n_nodes``
        and ``n_features`` are measured after preprocessing.
    """
    name = name.lower()
    if name not in _DATASET_FILES:
        raise NotImplementedError(
            f"Unknown dataset '{name}'. Supported: {sorted(_DATASET_FILES)}. "
            "Additional benchmarks (Wiki-CS, ogbn-arxiv, Amazon, CSBM) are planned "
            "for a later release."
        )

    data_dir = Path(data_dir) if data_dir is not None else paths.DATA_DIR
    npz_path = data_dir / _DATASET_FILES[name]
    if not npz_path.exists():
        raise FileNotFoundError(f"Dataset file not found: {npz_path}")

    dataset = np.load(npz_path)
    A = sp.csr_matrix((np.ones(dataset["A"].shape[1]).astype(int), dataset["A"]))
    if name == "cora":
        X = dataset["X"]
    else:
        X = sp.csr_matrix((np.ones(dataset["X"].shape[1]), dataset["X"]), dtype=np.float32).todense()
    y = dataset["y"]

    # Cora is already a single connected component in this release; the others are
    # restricted to their largest connected component.
    select_lcc = name != "cora"
    graph = SparseGraph(A, X, y).standardize(
        make_unweighted=True, make_undirected=True, no_self_loops=True, select_lcc=select_lcc
    )

    attr = torch.FloatTensor(graph.attr_matrix).to(device)
    adj = torch_sparse.SparseTensor.from_scipy(graph.adj_matrix).coalesce().to(device)
    labels = torch.LongTensor(graph.labels).to(device)

    n_nodes, n_features = attr.shape
    n_classes = int(labels.max().item()) + 1

    return attr, adj, labels, n_nodes, n_features, n_classes


def transductive_split(n_nodes: int, train_size: float = 0.3, val_size: float = 0.1,
                       test_size: float = 0.3, seed: int = 12138):
    """Random transductive train/val/test split over ``range(n_nodes)``.

    Returns ``(idx_train, idx_val, idx_test)`` as integer arrays. Sizes are
    fractions of all nodes (they need not sum to 1; remaining nodes are unused).
    Matches the split used for the paper's main experiments (30% train labels).
    """
    index = np.arange(n_nodes)
    idx_train_val, idx_test = train_test_split(
        index, random_state=seed,
        train_size=(train_size + val_size), test_size=test_size, stratify=None,
    )
    idx_train, idx_val = train_test_split(
        idx_train_val, random_state=seed,
        train_size=(train_size / (train_size + val_size)),
        test_size=(val_size / (train_size + val_size)), stratify=None,
    )
    return idx_train, idx_val, idx_test
