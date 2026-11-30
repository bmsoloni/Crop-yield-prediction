"""
Sub-Task 2: Data Preprocessing & Feature Engineering
  - Align and normalize temporal time-series
  - Spectral indices (NDVI, EVI)
  - Static feature extraction (soil + field)
  - PyTorch Dataset class
  - Train/val/test splits (by year to prevent temporal leakage)
"""

import os
import pickle
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Tuple, Dict, Optional
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import torch
from torch.utils.data import Dataset, DataLoader


PROCESSED_DIR = Path("data/processed")
SPLITS_DIR    = Path("data/splits")

TRAIN_YEARS = list(range(2000, 2017))
VAL_YEARS   = list(range(2017, 2020))
TEST_YEARS  = list(range(2020, 2023))

# ------------------------------------------------------------------ #
# Sub-Task 2 — Spectral indices
# ------------------------------------------------------------------ #

def compute_ndvi(nir: np.ndarray, red: np.ndarray) -> np.ndarray:
    """NDVI = (NIR - RED) / (NIR + RED)"""
    return np.where((nir + red) > 0, (nir - red) / (nir + red + 1e-8), 0.0)


def compute_evi(nir: np.ndarray, red: np.ndarray, blue: np.ndarray,
                G: float = 2.5, C1: float = 6.0, C2: float = 7.5, L: float = 1.0) -> np.ndarray:
    """EVI = G * (NIR - RED) / (NIR + C1*RED - C2*BLUE + L)"""
    denom = nir + C1 * red - C2 * blue + L
    return np.where(np.abs(denom) > 1e-8, G * (nir - red) / denom, 0.0)


def compute_lst_proxy(temp_air: np.ndarray, ndvi: np.ndarray) -> np.ndarray:
    """LST proxy from air temperature and vegetation cover."""
    return temp_air + (8.0 - 6.0 * ndvi)


# ------------------------------------------------------------------ #
# Temporal gap-filling (linear interpolation over NaN cloud gaps)
# ------------------------------------------------------------------ #

def fill_temporal_gaps(arr: np.ndarray) -> np.ndarray:
    """
    arr: (N, T, F) — interpolate NaN values along T axis.
    """
    out = arr.copy()
    N, T, F = out.shape
    for i in range(N):
        for f in range(F):
            ts = out[i, :, f]
            nan_mask = np.isnan(ts)
            if nan_mask.any() and not nan_mask.all():
                t_idx = np.arange(T)
                out[i, :, f] = np.interp(t_idx, t_idx[~nan_mask], ts[~nan_mask])
    return out


# ------------------------------------------------------------------ #
# Normalize temporal tensor and static features
# ------------------------------------------------------------------ #

def normalize_temporal(
    train_arr: np.ndarray,
    val_arr:   np.ndarray,
    test_arr:  np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, StandardScaler]:
    """Fit StandardScaler on train, apply to all splits. Reshape to (N*T, F)."""
    N_tr, T, F = train_arr.shape
    scaler = StandardScaler()
    scaler.fit(train_arr.reshape(-1, F))
    train_scaled = scaler.transform(train_arr.reshape(-1, F)).reshape(train_arr.shape)
    val_scaled   = scaler.transform(val_arr.reshape(-1, F)).reshape(val_arr.shape)
    test_scaled  = scaler.transform(test_arr.reshape(-1, F)).reshape(test_arr.shape)
    return train_scaled, val_scaled, test_scaled, scaler


def normalize_static(
    X_train: np.ndarray,
    X_val:   np.ndarray,
    X_test:  np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, StandardScaler]:
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_val_s   = scaler.transform(X_val)
    X_test_s  = scaler.transform(X_test)
    return X_train_s, X_val_s, X_test_s, scaler


# ------------------------------------------------------------------ #
# Build static feature matrix from yield + soil + climate DataFrames
# ------------------------------------------------------------------ #

def build_static_features(
    yield_df:   pd.DataFrame,
    soil_df:    pd.DataFrame,
    climate_df: pd.DataFrame,
) -> Tuple[pd.DataFrame, list]:
    """
    Merge all static (non-temporal) agronomic features.
    Returns merged DataFrame and feature column names.
    Preserves original row order (1 row per field-year).
    """
    df = yield_df.copy().reset_index(drop=True)

    # Soil: one row per field_id — deduplicate before merging
    soil_clean = soil_df.drop(columns=["latitude", "longitude"], errors="ignore")
    soil_clean = soil_clean.drop_duplicates(subset=["field_id"])
    df = df.merge(soil_clean, on="field_id", how="left")

    # Climate: one row per (field_id, year) — deduplicate before merging
    climate_clean = climate_df.drop_duplicates(subset=["field_id", "year"])
    df = df.merge(climate_clean, on=["field_id", "year"], how="left")

    # Encode state as integer
    df["state_enc"] = df["state"].astype("category").cat.codes

    # Field area proxy (synthetic)
    rng = np.random.default_rng(42)
    df["field_area_ha"] = rng.uniform(1, 100, len(df)).round(1)

    # Irrigation proxy
    df["irrigation"] = (df["field_area_ha"] > 50).astype(int)

    # Keep year as a feature (critical for temporal split to work)
    # so models can learn the yield improvement trend
    drop_cols = {"field_id", "state", "yield_tha", "latitude", "longitude"}
    feat_cols = [c for c in df.columns if c not in drop_cols and df[c].dtype != object]

    # Fill any remaining NaN with column median
    df[feat_cols] = df[feat_cols].fillna(df[feat_cols].median())

    return df, feat_cols


# ------------------------------------------------------------------ #
# Temporal-split train/val/test
# ------------------------------------------------------------------ #

def split_by_year(
    df: pd.DataFrame,
    timeseries: np.ndarray,
    train_years = TRAIN_YEARS,
    val_years   = VAL_YEARS,
    test_years  = TEST_YEARS,
) -> Dict:
    """Split by year (no temporal leakage). Returns dict of indices."""
    tr_idx  = df.index[df["year"].isin(train_years)].tolist()
    val_idx = df.index[df["year"].isin(val_years)].tolist()
    te_idx  = df.index[df["year"].isin(test_years)].tolist()

    return {
        "train": {"idx": tr_idx,  "ts": timeseries[tr_idx]},
        "val":   {"idx": val_idx, "ts": timeseries[val_idx]},
        "test":  {"idx": te_idx,  "ts": timeseries[te_idx]},
    }


# ------------------------------------------------------------------ #
# PyTorch Dataset
# ------------------------------------------------------------------ #

class CropYieldDataset(Dataset):
    """
    Returns per-sample:
        temporal  : (T, F_temporal) float32 tensor
        static    : (F_static,)     float32 tensor
        label     : scalar          float32 tensor
        field_idx : int             (for graph indexing)
    """

    def __init__(
        self,
        temporal:  np.ndarray,   # (N, T, F)
        static:    np.ndarray,   # (N, F_static)
        labels:    np.ndarray,   # (N,)
        field_idx: np.ndarray,   # (N,) global node index in graph
    ):
        self.temporal  = torch.tensor(temporal,  dtype=torch.float32)
        self.static    = torch.tensor(static,    dtype=torch.float32)
        self.labels    = torch.tensor(labels,    dtype=torch.float32)
        self.field_idx = torch.tensor(field_idx, dtype=torch.long)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx):
        return (
            self.temporal[idx],
            self.static[idx],
            self.labels[idx],
            self.field_idx[idx],
        )


# ------------------------------------------------------------------ #
# Full preprocessing pipeline
# ------------------------------------------------------------------ #

def build_processed_data(
    yield_df:    pd.DataFrame,
    soil_df:     pd.DataFrame,
    climate_df:  pd.DataFrame,
    timeseries:  np.ndarray,
    save:        bool = True,
) -> Dict:
    """
    Master preprocessing function.
    Returns processed splits ready for model input.
    """
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    SPLITS_DIR.mkdir(parents=True, exist_ok=True)

    print("[Preprocess] Building static feature matrix ...")
    merged_df, feat_cols = build_static_features(yield_df, soil_df, climate_df)
    merged_df = merged_df.reset_index(drop=True)   # ensure 0-based positional index

    print("[Preprocess] Splitting by year (no temporal leakage) ...")
    splits = split_by_year(merged_df, timeseries)

    tr_idx  = splits["train"]["idx"]
    val_idx = splits["val"]["idx"]
    te_idx  = splits["test"]["idx"]

    X_tr  = merged_df.loc[tr_idx,  feat_cols].values.astype(np.float32)
    X_val = merged_df.loc[val_idx, feat_cols].values.astype(np.float32)
    X_te  = merged_df.loc[te_idx,  feat_cols].values.astype(np.float32)
    y_tr  = merged_df.loc[tr_idx,  "yield_tha"].values.astype(np.float32)
    y_val = merged_df.loc[val_idx, "yield_tha"].values.astype(np.float32)
    y_te  = merged_df.loc[te_idx,  "yield_tha"].values.astype(np.float32)

    ts_tr  = fill_temporal_gaps(splits["train"]["ts"].astype(np.float32))
    ts_val = fill_temporal_gaps(splits["val"]["ts"].astype(np.float32))
    ts_te  = fill_temporal_gaps(splits["test"]["ts"].astype(np.float32))

    print("[Preprocess] Normalizing features ...")
    X_tr_s, X_val_s, X_te_s, static_scaler = normalize_static(X_tr, X_val, X_te)
    ts_tr_s, ts_val_s, ts_te_s, ts_scaler   = normalize_temporal(ts_tr, ts_val, ts_te)

    # Unique field IDs for graph node indexing
    unique_fields = merged_df["field_id"].unique()
    field_id_map  = {fid: i for i, fid in enumerate(unique_fields)}
    fi_tr  = merged_df.loc[tr_idx,  "field_id"].map(field_id_map).values
    fi_val = merged_df.loc[val_idx, "field_id"].map(field_id_map).values
    fi_te  = merged_df.loc[te_idx,  "field_id"].map(field_id_map).values

    # Datasets
    ds_train = CropYieldDataset(ts_tr_s,  X_tr_s,  y_tr,  fi_tr)
    ds_val   = CropYieldDataset(ts_val_s, X_val_s, y_val, fi_val)
    ds_test  = CropYieldDataset(ts_te_s,  X_te_s,  y_te,  fi_te)

    result = {
        "datasets":      {"train": ds_train, "val": ds_val, "test": ds_test},
        "arrays": {
            "X_train": X_tr_s,  "X_val": X_val_s,  "X_test": X_te_s,
            "ts_train": ts_tr_s, "ts_val": ts_val_s, "ts_test": ts_te_s,
            "y_train": y_tr,    "y_val": y_val,     "y_test": y_te,
        },
        "meta": {
            "feat_cols":    feat_cols,
            "n_fields":     len(unique_fields),
            "field_id_map": field_id_map,
            "merged_df":    merged_df,
        },
        "scalers": {"static": static_scaler, "temporal": ts_scaler},
    }

    if save:
        import joblib
        joblib.dump(static_scaler, PROCESSED_DIR / "static_scaler.pkl")
        joblib.dump(ts_scaler,     PROCESSED_DIR / "ts_scaler.pkl")
        merged_df.to_csv(PROCESSED_DIR / "static_features.csv", index=False)
        merged_df[["field_id", "year", "yield_tha"]].to_csv(PROCESSED_DIR / "labels.csv", index=False)
        np.save(PROCESSED_DIR / "timeseries.npy", timeseries)
        print(f"[Preprocess] Processed data saved -> {PROCESSED_DIR}")

    print(f"[Preprocess] Train={len(ds_train)}, Val={len(ds_val)}, Test={len(ds_test)}")
    print(f"[Preprocess] Static features={len(feat_cols)}, Temporal shape={ts_tr_s.shape}")
    return result
