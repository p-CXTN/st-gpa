"""Base GNN architectures used as ST-GPA partition classifiers."""

from .appnp import APPNPModel
from .gat import GATModel
from .gcn import GCNModel

__all__ = ["GCNModel", "GATModel", "APPNPModel"]
