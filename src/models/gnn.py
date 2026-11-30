"""
Sub-Task 5B: Graph Neural Network (GAT / GraphSAGE)
2-layer Graph Attention Network with multi-head attention.
Falls back to MLP message-passing when torch_geometric is unavailable.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple

try:
    from torch_geometric.nn import GATConv, SAGEConv
    _HAS_PYG = True
except ImportError:
    _HAS_PYG = False


# ------------------------------------------------------------------ #
# Fallback: simple MLP neighbourhood aggregation (no PyG needed)
# ------------------------------------------------------------------ #

class SimpleMPLayer(nn.Module):
    """
    Manual message-passing layer for environments without torch_geometric.
    For each node: aggregate neighbours via mean pooling + linear transform.
    """
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.lin_self  = nn.Linear(in_channels, out_channels)
        self.lin_neigh = nn.Linear(in_channels, out_channels)
        self.norm      = nn.LayerNorm(out_channels)

    def forward(
        self,
        x:           torch.Tensor,       # (N, in_channels)
        edge_index:  torch.Tensor,       # (2, E)
        edge_weight: Optional[torch.Tensor] = None,  # (E,)
    ) -> torch.Tensor:
        N = x.size(0)
        if edge_index.shape[1] == 0:
            # No edges: return self-transform only
            return self.norm(F.elu(self.lin_self(x)))

        src, dst = edge_index[0], edge_index[1]
        # Clamp to valid node range (safety for local subgraph)
        src = src.clamp(0, N - 1)
        dst = dst.clamp(0, N - 1)

        neigh_sum = torch.zeros_like(x)
        count     = torch.zeros(N, 1, device=x.device)
        D         = x.size(1)

        dst_exp = dst.unsqueeze(-1).expand(-1, D)   # (E, D)
        if edge_weight is not None:
            w = edge_weight.unsqueeze(-1)            # (E, 1)
            neigh_sum.scatter_add_(0, dst_exp, x[src] * w)
        else:
            neigh_sum.scatter_add_(0, dst_exp, x[src])
        count.scatter_add_(0, dst.unsqueeze(-1), torch.ones(len(dst), 1, device=x.device))
        neigh_mean = neigh_sum / (count + 1e-8)

        out = self.lin_self(x) + self.lin_neigh(neigh_mean)
        return self.norm(F.elu(out))


# ------------------------------------------------------------------ #
# Sub-Task 5B: GAT / GraphSAGE Module
# ------------------------------------------------------------------ #

class SpatialGNN(nn.Module):
    """
    2-layer Graph Neural Network for spatial field embedding.
    Uses GATConv (multi-head attention) if torch_geometric available,
    else falls back to SimpleMPLayer.

    Input : (N, D_in)  node features
    Output: (N, D_out) spatially-enriched embeddings
    """

    def __init__(
        self,
        in_channels:  int = 256,
        hidden_dim:   int = 256,
        out_dim:      int = 256,
        n_heads:      int = 4,
        dropout:      float = 0.3,
        gnn_type:     str = "gat",    # "gat" | "graphsage" | "simple"
    ):
        super().__init__()
        self.dropout  = dropout
        self.gnn_type = gnn_type

        if _HAS_PYG and gnn_type in ("gat", "graphsage"):
            if gnn_type == "gat":
                # Layer 1: in_channels -> hidden_dim (n_heads heads, concat)
                self.conv1 = GATConv(in_channels, hidden_dim // n_heads,
                                     heads=n_heads, dropout=dropout, concat=True)
                # Layer 2: hidden_dim -> out_dim (single head, mean)
                self.conv2 = GATConv(hidden_dim, out_dim,
                                     heads=1, dropout=dropout, concat=False)
            else:  # GraphSAGE
                self.conv1 = SAGEConv(in_channels, hidden_dim)
                self.conv2 = SAGEConv(hidden_dim, out_dim)
        else:
            # Fallback
            print("[GNN] Using SimpleMPLayer (no PyG).")
            self.conv1 = SimpleMPLayer(in_channels, hidden_dim)
            self.conv2 = SimpleMPLayer(hidden_dim, out_dim)
            self.gnn_type = "simple"

        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(out_dim)
        self.drop  = nn.Dropout(dropout)

    def forward(
        self,
        x:           torch.Tensor,              # (N, in_channels)
        edge_index:  torch.Tensor,              # (2, E)
        edge_weight: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if _HAS_PYG and self.gnn_type in ("gat", "graphsage"):
            if self.gnn_type == "gat":
                x = self.drop(x)
                x = F.elu(self.conv1(x, edge_index))
                x = self.norm1(x)
                x = self.drop(x)
                x = self.conv2(x, edge_index)
                x = self.norm2(x)
            else:
                x = F.relu(self.conv1(x, edge_index))
                x = self.norm1(self.drop(x))
                x = self.conv2(x, edge_index)
                x = self.norm2(x)
        else:
            x = self.conv1(x, edge_index, edge_weight)
            x = self.drop(x)
            x = self.conv2(x, edge_index, edge_weight)

        return x  # (N, out_dim)
