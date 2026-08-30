"""Data layer: dataset loading, the SparseGraph container, and graph partitioning."""

from .datasets import (
    NODE_COUNTS,
    load_dataset,
    md5_hash_pair,
    md5_hash_single,
    transductive_split,
)
from .partitioning import LabelPartition, StructurePartition
from .sparse_graph import (
    SparseGraph,
    create_subgraph,
    largest_connected_components,
    remove_self_loops,
)

__all__ = [
    "load_dataset",
    "transductive_split",
    "NODE_COUNTS",
    "md5_hash_pair",
    "md5_hash_single",
    "StructurePartition",
    "LabelPartition",
    "SparseGraph",
    "create_subgraph",
    "largest_connected_components",
    "remove_self_loops",
]
