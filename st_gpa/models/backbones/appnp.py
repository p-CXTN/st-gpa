"""APPNP backbone."""

import torch
import torch.nn as nn
from torch_geometric.nn.conv import APPNP


class APPNPModel(torch.nn.Module):
    """A 2-layer MLP followed by APPNP propagation (``K=10``, ``alpha=0.1``).

    ``forward(x, edge_index)`` returns class logits.
    """

    def __init__(self, in_channels, hidden_channels, out_channels, **kwargs):
        super().__init__()
        self.mlp1 = nn.Linear(in_channels, hidden_channels)
        self.relu = torch.nn.ReLU()
        self.mlp2 = nn.Linear(hidden_channels, out_channels)
        self.appnp = APPNP(K=10, alpha=0.1, cached=True)

    def forward(self, x, edge_index, **kwargs):
        hidden = self.mlp1(x)
        hidden = self.relu(hidden)
        hidden = self.mlp2(hidden)
        hidden = self.appnp(hidden, edge_index)
        return hidden
