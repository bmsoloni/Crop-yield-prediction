"""
Sub-Task 5A: Graph Builder
Constructs a PyTorch Geometric Data object from field spatial data.
  - Nodes: crop fields / counties
  - Edges: k-NN spatial adjacency based on Haversine distance
  - Edge weights: inverse distance (normalized)
"""

import numpy as np
import pandas as pd
import torch
from pathlib import Path
from typing import Tuple, Optional
from sklearn.neighbors import NearestNeighbors


PROCESSED_DIR = Path("data/processed")


# ------------------------------------------------------------------ #
# Haversine distance (vectorized)
# ------------------------------------------------------------------ #

def haversine_matrix(lats: np.ndarray, lons: np.ndarray) -> np.ndarray:
    """
    Compute pairwise Haversine distances (km) between N points.
    Returns (N, N) matrix.
    """
    R = 6371.0  # Earth radius km
    lat_r = np.radians(lats)
    lon_r = np.radians(lons)
    dlat = lat_r[:, None] - lat_r[None, :]
    dlon = lon_r[:, None] - lon_r[None, :]
    a = np.sin(dlat / 2) ** 2 + np.cos(lat_r[:, None]) * np.cos(lat_r[None, :]) * np.sin(dlon / 2) ** 2
    return 2 * R * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


# ------------------------------------------------------------------ #
# Build k-NN edge index from coordinates
# ------------------------------------------------------------------ #

def build_spatial_edges(
    lats: np.ndarray,
    lons: np.ndarray,
    k:    int = 6,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Build k-NN spatial graph edges using Haversine distance.

    Returns
    -------
    edge_index : (2, E) long tensor
    edge_weight: (E,)   float tensor (inverse distance, normalized)
    """
    coords = np.stack([lats, lons], axis=1)
    nbrs   = NearestNeighbors(n_neighbors=k + 1, algorithm="ball_tree",
                               metric="haversine").fit(np.radians(coords))
    distances, indices = nbrs.kneighbors(np.radians(coords))

    rows, cols, weights = [], [], []
    for i, (dists, nbr_idx) in enumerate(zip(distances, indices)):
        for dist, j in zip(dists[1:], nbr_idx[1:]):   # skip self
            rows.append(i)
            cols.append(j)
            w = 1.0 / (dist * 6371 + 1e-6)             # inverse km distance
            weights.append(w)

    # Normalize weights
    weights = np.array(weights, dtype=np.float32)
    weights /= (weights.max() + 1e-8)

    edge_index  = torch.tensor([rows, cols], dtype=torch.long)
    edge_weight = torch.tensor(weights, dtype=torch.float32)
    return edge_index, edge_weight


# ------------------------------------------------------------------ #
# Build PyG Data object (or simple dict if PyG unavailable)
# ------------------------------------------------------------------ #

def build_graph(
    node_features: np.ndarray,         # (N_fields, D_node) — static or combined
    lats:          np.ndarray,          # (N_fields,)
    lons:          np.ndarray,          # (N_fields,)
    labels:        Optional[np.ndarray] = None,  # (N_fields,) or None
    k:             int = 6,
    save_path:     Optional[Path] = PROCESSED_DIR / "graph.pkl",
) -> dict:
    """
    Build graph structure dict (compatible with or without torch_geometric).
    Returns a dict with keys: x, edge_index, edge_weight, y, pos.
    """
    import pickle

    N = len(lats)
    print(f"[GraphBuilder] Building {k}-NN graph for {N} nodes ...")
    edge_index, edge_weight = build_spatial_edges(lats, lons, k=k)
    print(f"[GraphBuilder] Edges: {edge_index.shape[1]}, avg degree={edge_index.shape[1]/N:.1f}")

    graph = {
        "x":           torch.tensor(node_features, dtype=torch.float32),
        "edge_index":  edge_index,
        "edge_weight": edge_weight,
        "y":           torch.tensor(labels, dtype=torch.float32) if labels is not None else None,
        "pos":         torch.tensor(np.stack([lats, lons], axis=1), dtype=torch.float32),
        "num_nodes":   N,
    }

    # Also wrap in PyG Data if available
    try:
        from torch_geometric.data import Data
        graph["pyg"] = Data(
            x=graph["x"],
            edge_index=edge_index,
            edge_attr=edge_weight.unsqueeze(1),
            y=graph["y"],
            pos=graph["pos"],
        )
        print("[GraphBuilder] PyG Data object created.")
    except ImportError:
        graph["pyg"] = None
        print("[GraphBuilder] torch_geometric not available; using dict graph.")

    if save_path:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        with open(save_path, "wb") as f:
            pickle.dump({k: v for k, v in graph.items() if k != "pyg"}, f)
        print(f"[GraphBuilder] Graph saved -> {save_path}")

    return graph
