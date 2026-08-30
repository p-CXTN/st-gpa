"""Two-layer GAT backbone."""

import torch
import torch.nn.functional as F
from torch_geometric.nn import GATConv


class GATModel(torch.nn.Module):
    """``GATConv(8 heads) -> ELU -> GATConv(1 head)``.

    ``forward(x, edge_index)`` returns class logits.
    """

    def __init__(self, in_channels, hidden_channels, out_channels, dropout=0.0, **kwargs):
        super().__init__()
        self.gat1 = GATConv(in_channels, hidden_channels, heads=8, dropout=dropout)
        self.gat2 = GATConv(8 * hidden_channels, out_channels, heads=1, concat=False, dropout=dropout)

    def forward(self, x, edge_index, **kwargs):
        x = F.elu(self.gat1(x, edge_index))
        x = self.gat2(x, edge_index)
        return x
