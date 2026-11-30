"""
Sub-Task 1: Data Downloaders
Downloads/simulates:
  - USDA NASS Quick Stats yield CSV
  - SoilGrids REST API (soil properties)
  - ERA5-Land climate data (stub — requires CDS API key)
  - MODIS NDVI/EVI/LST (synthetic if no GEE access)
"""

import os
import json
import requests
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Optional


RAW_DIR = Path("data/raw")

COUNTIES = {
    "Iowa": {"fips_prefix": "19", "n_counties": 99,
             "lat_range": (40.4, 43.5), "lon_range": (-96.6, -90.1)},
    "Illinois": {"fips_prefix": "17", "n_counties": 102,
                 "lat_range": (36.9, 42.5), "lon_range": (-91.5, -87.5)},
    "Indiana": {"fips_prefix": "18", "n_counties": 92,
                "lat_range": (37.8, 41.8), "lon_range": (-88.1, -84.8)},
}

YEARS = list(range(2000, 2023))


# ------------------------------------------------------------------ #
# Utilities
# ------------------------------------------------------------------ #

def _ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def _save_csv(df: pd.DataFrame, path: Path, label: str) -> None:
    df.to_csv(path, index=False)
    print(f"[Download] {label}: {len(df)} rows -> {path}")


# ------------------------------------------------------------------ #
# 1. USDA NASS Quick Stats — Yield Labels
# ------------------------------------------------------------------ #

def download_usda_nass(
    api_key: Optional[str] = None,
    save_path: Path = RAW_DIR / "usda_nass" / "corn_yield.csv",
) -> pd.DataFrame:
    """
    Download corn yield data from USDA NASS Quick Stats API.
    Falls back to realistic synthetic data if API key unavailable.

    Real API: https://quickstats.nass.usda.gov/api
    """
    _ensure_dir(save_path.parent)

    if api_key:
        url = "https://quickstats.nass.usda.gov/api/api_GET/"
        params = {
            "key": api_key,
            "source_desc": "SURVEY",
            "sector_desc": "CROPS",
            "group_desc": "FIELD CROPS",
            "commodity_desc": "CORN",
            "statisticcat_desc": "YIELD",
            "unit_desc": "BU / ACRE",
            "state_name": "IOWA,ILLINOIS,INDIANA",
            "year__GE": "2000",
            "year__LE": "2022",
            "format": "JSON",
        }
        try:
            resp = requests.get(url, params=params, timeout=30)
            resp.raise_for_status()
            data = resp.json()["data"]
            df = pd.DataFrame(data)[["year", "state_name", "county_name", "Value"]]
            df.columns = ["year", "state", "county", "yield_bu_acre"]
            df["yield_tha"] = df["yield_bu_acre"].astype(float) * 0.0628  # bu/acre -> t/ha
            _save_csv(df, save_path, "USDA NASS (real)")
            return df
        except Exception as exc:
            print(f"[Download] USDA NASS API failed ({exc}). Using synthetic data.")

    # Synthetic fallback
    rng = np.random.default_rng(42)
    rows = []
    for state, meta in COUNTIES.items():
        n = meta["n_counties"]
        for year in YEARS:
            base_yield = 10.0 + rng.normal(0, 0.8, n)        # ~10 t/ha
            trend      = 0.05 * (year - 2000)                 # yield improvement
            drought_yr = year in [2002, 2012, 2020]
            if drought_yr:
                base_yield *= rng.uniform(0.7, 0.85, n)
            yields = np.clip(base_yield + trend + rng.normal(0, 0.5, n), 2, 18)
            lats = rng.uniform(*meta["lat_range"], n)
            lons = rng.uniform(*meta["lon_range"], n)
            for i in range(n):
                rows.append({
                    "field_id":   f"{meta['fips_prefix']}{i:03d}",
                    "state":      state,
                    "year":       year,
                    "latitude":   round(lats[i], 4),
                    "longitude":  round(lons[i], 4),
                    "yield_tha":  round(yields[i], 3),
                })

    df = pd.DataFrame(rows)
    _save_csv(df, save_path, "USDA NASS (synthetic)")
    return df


# ------------------------------------------------------------------ #
# 2. SoilGrids REST API — Soil Properties
# ------------------------------------------------------------------ #

def download_soilgrids(
    field_df: pd.DataFrame,
    save_path: Path = RAW_DIR / "soilgrids" / "soil_properties.csv",
    use_api: bool = False,
) -> pd.DataFrame:
    """
    Download soil properties from SoilGrids REST API for each field centroid.
    Falls back to synthetic soil data.

    Real API: https://rest.soilgrids.org/soilgrids/v2.0/properties/query
    """
    _ensure_dir(save_path.parent)

    if use_api:
        SOIL_PROPS = ["nitrogen", "phh2o", "soc", "clay", "sand", "silt", "bdod"]
        rows = []
        for _, row in field_df.drop_duplicates("field_id").iterrows():
            url = "https://rest.soilgrids.org/soilgrids/v2.0/properties/query"
            params = {"lon": row["longitude"], "lat": row["latitude"],
                      "property": SOIL_PROPS, "depth": "0-30cm", "value": "mean"}
            try:
                resp = requests.get(url, params=params, timeout=15)
                resp.raise_for_status()
                props = resp.json()["properties"]["layers"]
                soil_row = {"field_id": row["field_id"]}
                for p in props:
                    soil_row[p["name"]] = p["depths"][0]["values"]["mean"]
                rows.append(soil_row)
            except Exception:
                rows.append({"field_id": row["field_id"]})
        df = pd.DataFrame(rows).fillna(method="median")
        _save_csv(df, save_path, "SoilGrids (real)")
        return df

    # Synthetic soil data
    rng = np.random.default_rng(42)
    unique_fields = field_df[["field_id", "latitude", "longitude"]].drop_duplicates()
    n = len(unique_fields)

    soil_df = unique_fields.copy()
    soil_df["nitrogen_mg_kg"]  = rng.uniform(500, 2500, n).round(1)
    soil_df["ph_h2o"]          = rng.uniform(5.5, 7.8, n).round(2)
    soil_df["soc_dg_kg"]       = rng.uniform(50, 400, n).round(1)
    soil_df["clay_pct"]        = rng.uniform(10, 55, n).round(1)
    soil_df["sand_pct"]        = rng.uniform(10, 70, n).round(1)
    soil_df["silt_pct"]        = (100 - soil_df["clay_pct"] - soil_df["sand_pct"]).round(1)
    soil_df["bulk_density"]    = rng.uniform(1.0, 1.7, n).round(2)
    soil_df["organic_matter"]  = rng.uniform(0.5, 6.0, n).round(2)

    _save_csv(soil_df, save_path, "SoilGrids (synthetic)")
    return soil_df


# ------------------------------------------------------------------ #
# 3. ERA5-Land Climate Data
# ------------------------------------------------------------------ #

def download_era5(
    field_df: pd.DataFrame,
    save_path: Path = RAW_DIR / "era5" / "climate.csv",
    cds_api_key: Optional[str] = None,
) -> pd.DataFrame:
    """
    Download ERA5-Land climate data.
    Real download requires CDS API key: https://cds.climate.copernicus.eu
    Falls back to synthetic climate data.
    """
    _ensure_dir(save_path.parent)

    if cds_api_key:
        print("[Download] ERA5: CDS API available but real download not implemented in demo.")
        print("           Install cdsapi and configure ~/.cdsapirc for real data.")

    # Synthetic ERA5 proxy
    rng = np.random.default_rng(42)
    rows = []
    unique_field_years = field_df[["field_id", "year", "latitude"]].drop_duplicates()

    for _, row in unique_field_years.iterrows():
        # Growing season (Apr-Oct) aggregates
        lat_factor = (row["latitude"] - 37) / 6   # north -> cooler
        base_temp  = 22 - lat_factor * 3
        rows.append({
            "field_id":        row["field_id"],
            "year":            row["year"],
            "temp_mean_c":     round(base_temp + rng.normal(0, 1.5), 2),
            "temp_max_c":      round(base_temp + 8 + rng.normal(0, 2), 2),
            "rainfall_mm":     round(rng.uniform(300, 900), 1),
            "humidity_pct":    round(rng.uniform(55, 85), 1),
            "solar_rad_mj":    round(rng.uniform(14, 22), 2),
            "soil_moisture":   round(rng.uniform(0.15, 0.45), 3),
            "vpd_kpa":         round(rng.uniform(0.5, 3.0), 2),
        })

    df = pd.DataFrame(rows)
    _save_csv(df, save_path, "ERA5-Land (synthetic)")
    return df


# ------------------------------------------------------------------ #
# 4. MODIS NDVI/EVI/LST Time Series
# ------------------------------------------------------------------ #

def download_modis_timeseries(
    field_df: pd.DataFrame,
    n_timesteps: int = 23,
    save_path: Path = RAW_DIR / "modis" / "modis_timeseries.npy",
    metadata_path: Path = RAW_DIR / "modis" / "modis_metadata.csv",
) -> np.ndarray:
    """
    Simulate MODIS MOD13Q1 (NDVI/EVI) + MOD11A2 (LST) time series.
    Shape: (N_field_years, T=23, 7) where dim-2 is:
      [NDVI, EVI, LST_day, LST_night, rainfall_cum, temp_mean, soil_moisture]

    Real acquisition: use GEE Python API or sentinelhub.
    """
    _ensure_dir(save_path.parent)

    rng  = np.random.default_rng(42)
    rows = field_df[["field_id", "year", "yield_tha"]].values
    N    = len(rows)
    T    = n_timesteps
    F    = 7

    timeseries = np.zeros((N, T, F), dtype=np.float32)
    meta_rows  = []

    for i, (fid, year, y_true) in enumerate(rows):
        # Phenology: bell-curve NDVI peaking at mid-season (t=12)
        t_idx = np.arange(T)
        ndvi_base = 0.3 + 0.55 * np.exp(-0.5 * ((t_idx - 12) / 5) ** 2)
        evi_base  = 0.6 * ndvi_base

        timeseries[i, :, 0] = np.clip(ndvi_base + rng.normal(0, 0.03, T), 0, 1)       # NDVI
        timeseries[i, :, 1] = np.clip(evi_base  + rng.normal(0, 0.02, T), 0, 1)       # EVI
        timeseries[i, :, 2] = 28 + 10 * np.sin(np.pi * t_idx / T) + rng.normal(0, 1.5, T)  # LST day
        timeseries[i, :, 3] = timeseries[i, :, 2] - rng.uniform(5, 12, T)              # LST night
        timeseries[i, :, 4] = np.cumsum(rng.exponential(25, T)).clip(0, 900)           # rainfall cum
        timeseries[i, :, 5] = 15 + 12 * np.sin(np.pi * t_idx / T) + rng.normal(0, 1, T)  # temp
        timeseries[i, :, 6] = np.clip(0.25 + 0.2 * ndvi_base + rng.normal(0, 0.02, T), 0, 0.6)  # soil moisture

        meta_rows.append({"idx": i, "field_id": fid, "year": int(year)})

    np.save(save_path, timeseries)
    meta_df = pd.DataFrame(meta_rows)
    meta_df.to_csv(metadata_path, index=False)
    print(f"[Download] MODIS time-series (synthetic): {timeseries.shape} -> {save_path}")
    return timeseries


# ------------------------------------------------------------------ #
# Master download function
# ------------------------------------------------------------------ #

def download_all(
    usda_api_key: Optional[str] = None,
    cds_api_key:  Optional[str] = None,
) -> dict:
    """Run all downloaders and return paths dict."""
    print("\n[Sub-Task 1] Downloading / generating all raw datasets ...")
    yield_df  = download_usda_nass(api_key=usda_api_key)
    soil_df   = download_soilgrids(yield_df)
    climate_df = download_era5(yield_df, cds_api_key=cds_api_key)
    timeseries = download_modis_timeseries(yield_df)
    print("[Sub-Task 1] All raw data ready.\n")
    return {
        "yield":      yield_df,
        "soil":       soil_df,
        "climate":    climate_df,
        "timeseries": timeseries,
    }
