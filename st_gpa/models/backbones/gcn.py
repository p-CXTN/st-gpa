"""Two-layer GCN backbone — the base classifier used across the ST-GPA pipelines."""

import torch
from torch_geometric.nn import GCNConv


class GCNModel(torch.nn.Module):
    """``GCNConv -> ReLU -> Dropout -> GCNConv``.

    ``forward(x, edge_index)`` takes node features and the (partition's) edge index
    and returns class logits.
    """

    def __init__(self, in_channels, hidden_channels, out_channels, dropout=0.0, **kwargs):
        super().__init__()
        self.conv1 = GCNConv(in_channels, hidden_channels, cached=False, add_self_loops=True)
        self.relu = torch.nn.ReLU()
        self.dropout = torch.nn.Dropout(dropout)
        self.conv2 = GCNConv(hidden_channels, out_channels, cached=False, add_self_loops=True)

    def forward(self, x, edge_index=None, **kwargs):
        hidden = self.conv1(x, edge_index)
        hidden = self.relu(hidden)
        hidden = self.dropout(hidden)
        hidden = self.conv2(hidden, edge_index)
        return hidden
