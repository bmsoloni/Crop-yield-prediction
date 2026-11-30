"""
Sub-Task 6: Hybrid Fusion Model
Combines:
  - TemporalEncoder (BiLSTM or Transformer)
  - SpatialGNN (GAT or GraphSAGE)
  - Static feature MLP
Fusion: concat or gated
Regression head: MLP (512->256->128->1)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Dict, Tuple

from src.models.temporal_encoder import build_temporal_encoder
from src.models.gnn import SpatialGNN


class StaticEncoder(nn.Module):
    """MLP encoder for static agronomic features."""

    def __init__(self, in_dim: int, out_dim: int = 128, dropout: float = 0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 256),
            nn.GELU(),
            nn.BatchNorm1d(256),
            nn.Dropout(dropout),
            nn.Linear(256, out_dim),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class GatedFusion(nn.Module):
    """Learned gating: alpha * temporal + (1-alpha) * spatial."""

    def __init__(self, dim: int):
        super().__init__()
        self.gate_proj = nn.Linear(dim * 2, 1)

    def forward(self, h_temp: torch.Tensor, h_spat: torch.Tensor) -> torch.Tensor:
        alpha = torch.sigmoid(self.gate_proj(torch.cat([h_temp, h_spat], dim=-1)))
        return alpha * h_temp + (1 - alpha) * h_spat


class HybridCropYieldModel(nn.Module):
    """
    Full end-to-end hybrid model.

    forward(temporal_input, static_input, edge_index, edge_weight, field_idx)
      temporal_input  : (B, T, F_temporal)
      static_input    : (B, F_static)
      edge_index      : (2, E) graph edges (full graph, all N nodes)
      edge_weight     : (E,) edge weights
      field_idx       : (B,) global node indices for GNN lookup
    """

    def __init__(
        self,
        temporal_input_size: int = 7,
        static_input_size:   int = 15,
        n_graph_nodes:       int = 500,    # total nodes in the graph
        temporal_out_dim:    int = 256,
        gnn_out_dim:         int = 256,
        static_out_dim:      int = 128,
        gnn_in_dim:          int = 256,    # node feature dim going into GNN
        n_heads:             int = 4,
        dropout:             float = 0.3,
        encoder_type:        str = "bilstm",
        gnn_type:            str = "gat",
        fusion:              str = "concat",   # concat | gate
    ):
        super().__init__()
        self.fusion       = fusion
        self.n_graph_nodes = n_graph_nodes

        # 1. Temporal encoder
        self.temporal_enc = build_temporal_encoder(
            encoder_type=encoder_type,
            input_size=temporal_input_size,
            out_dim=temporal_out_dim,
            dropout=dropout,
        )

        # 2. Static encoder
        self.static_enc = StaticEncoder(static_input_size, static_out_dim, dropout)

        # 3. Node feature projector: temporal_emb -> graph node features
        self.node_proj = nn.Linear(temporal_out_dim, gnn_in_dim)

        # 4. Spatial GNN
        self.gnn = SpatialGNN(
            in_channels=gnn_in_dim,
            hidden_dim=gnn_out_dim,
            out_dim=gnn_out_dim,
            n_heads=n_heads,
            dropout=dropout,
            gnn_type=gnn_type,
        )

        # 5. Fusion
        if fusion == "gate":
            assert temporal_out_dim == gnn_out_dim, "Gate fusion requires equal dims"
            self.fusion_layer = GatedFusion(temporal_out_dim)
            fused_dim = temporal_out_dim + static_out_dim
        else:
            self.fusion_layer = None
            fused_dim = temporal_out_dim + gnn_out_dim + static_out_dim

        # 6. Regression head
        self.head = nn.Sequential(
            nn.Linear(fused_dim, 512),
            nn.GELU(),
            nn.BatchNorm1d(512),
            nn.Dropout(dropout),
            nn.Linear(512, 256),
            nn.GELU(),
            nn.BatchNorm1d(256),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.GELU(),
            nn.Linear(128, 1),
        )

        # Shared node embedding buffer (filled each forward pass)
        self._node_emb_cache: Optional[torch.Tensor] = None

    def forward(
        self,
        temporal_input: torch.Tensor,         # (B, T, F_temporal)
        static_input:   torch.Tensor,         # (B, F_static)
        edge_index:     torch.Tensor,         # (2, E) — full graph (N nodes)
        edge_weight:    Optional[torch.Tensor] = None,  # (E,)
        field_idx:      Optional[torch.Tensor] = None,  # (B,) node indices into N-node graph
        all_node_static: Optional[torch.Tensor] = None, # (N, F_static) all node statics
        all_node_temp:   Optional[torch.Tensor] = None, # (N, T, F_temp) all node temporals
    ) -> torch.Tensor:
        """
        Strategy: run GNN once over the FULL graph (N nodes) using cached embeddings,
        then pick out the B relevant nodes by field_idx.
        When field_idx is None (batch == full graph), use direct indexing.
        """
        B = temporal_input.size(0)

        # a. Temporal embedding for this batch
        h_temp = self.temporal_enc(temporal_input)      # (B, temporal_out_dim)

        # b. Static embedding for this batch
        h_stat = self.static_enc(static_input)          # (B, static_out_dim)

        # c. GNN runs on the FULL graph node set.
        #    We use h_temp as proxy node features (scatter batch embeddings to N nodes,
        #    aggregate via GNN, then gather back for each batch element).
        #    For efficiency in mini-batch mode: treat batch as a disconnected subgraph.
        h_node = self.node_proj(h_temp)                 # (B, gnn_in_dim)

        # Build a local edge index for the batch nodes only
        # (keep only edges where both endpoints are in this batch)
        if field_idx is not None and edge_index.shape[1] > 0:
            # Remap global field_idx to local 0..B-1 for GNN
            # Create a mapping: global node id -> local batch position
            local_map = torch.full((edge_index.max().item() + 1,), -1,
                                   dtype=torch.long, device=edge_index.device)
            local_map[field_idx] = torch.arange(B, device=edge_index.device)
            src_local = local_map[edge_index[0]]
            dst_local = local_map[edge_index[1]]
            valid = (src_local >= 0) & (dst_local >= 0)
            if valid.sum() > 0:
                local_edge_index  = torch.stack([src_local[valid], dst_local[valid]])
                local_edge_weight = edge_weight[valid] if edge_weight is not None else None
            else:
                # No cross-batch edges: use self-loops so GNN still runs
                local_edge_index  = torch.stack([torch.arange(B, device=h_node.device),
                                                  torch.arange(B, device=h_node.device)])
                local_edge_weight = None
            h_spat = self.gnn(h_node, local_edge_index, local_edge_weight)
        else:
            # No field indexing — treat batch as the graph
            # Build self-loop edges for isolated nodes
            self_loops = torch.arange(B, device=h_node.device)
            self_loop_edges = torch.stack([self_loops, self_loops])
            h_spat = self.gnn(h_node, self_loop_edges, None)      # (B, gnn_out_dim)

        # d. Fusion
        if self.fusion == "gate":
            h_fused = torch.cat([self.fusion_layer(h_temp, h_spat), h_stat], dim=-1)
        else:
            h_fused = torch.cat([h_temp, h_spat, h_stat], dim=-1)  # (B, fused_dim)

        # e. Predict yield
        return self.head(h_fused).squeeze(-1)                       # (B,)

    def count_parameters(self) -> Dict[str, int]:
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        per_module = {
            name: sum(p.numel() for p in mod.parameters())
            for name, mod in self.named_children()
        }
        return {"total": total, "trainable": trainable, **per_module}
