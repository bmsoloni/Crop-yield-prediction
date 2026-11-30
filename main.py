"""
main.py -- Hybrid Graph-Temporal Deep Learning for Crop Yield Prediction
==========================================================================
Usage:
    python main.py --mode train            # full pipeline
    python main.py --mode train --epochs 10 --samples 500   # quick smoke test
    python main.py --mode eval             # evaluate saved checkpoints only
    python main.py --mode train --encoder transformer --gnn graphsage
    python main.py --mode train --skip-gnn # classical baselines only
"""

import argparse
import os
import sys
import numpy as np
import torch
import yaml
from pathlib import Path
from torch.utils.data import DataLoader

# ------------------------------------------------------------------ #
# CLI
# ------------------------------------------------------------------ #
parser = argparse.ArgumentParser(description="Hybrid Graph-Temporal Crop Yield Prediction")
parser.add_argument("--mode",     type=str, default="train",   choices=["train", "eval"])
parser.add_argument("--samples",  type=int, default=2000,  help="Synthetic dataset size")
parser.add_argument("--epochs",   type=int, default=60,    help="GNN training epochs")
parser.add_argument("--encoder",  type=str, default="bilstm", choices=["bilstm", "transformer"])
parser.add_argument("--gnn",      type=str, default="gat",    choices=["gat", "graphsage"])
parser.add_argument("--fusion",   type=str, default="concat",  choices=["concat", "gate"])
parser.add_argument("--skip-gnn", action="store_true",         help="Skip deep model, run baselines only")
parser.add_argument("--batch",    type=int, default=64,        help="Batch size")
parser.add_argument("--mlflow",   action="store_true",         help="Enable MLflow tracking")
args = parser.parse_args()

# ------------------------------------------------------------------ #
# Load config
# ------------------------------------------------------------------ #
CFG_PATH = Path("training/config.yaml")
with open(CFG_PATH) as f:
    cfg = yaml.safe_load(f)

# CLI overrides
cfg["training"]["epochs"]     = args.epochs
cfg["training"]["batch_size"] = args.batch
cfg["model"]["temporal_encoder"] = args.encoder
cfg["model"]["gnn_type"]         = args.gnn
cfg["model"]["fusion"]           = args.fusion

# Create all directories
for d in ["data/raw/modis", "data/raw/era5", "data/raw/soilgrids", "data/raw/usda_nass",
          "data/processed", "data/splits", "experiments/checkpoints",
          "experiments/mlflow", "outputs"]:
    os.makedirs(d, exist_ok=True)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

print("\n" + "=" * 70)
print("   Hybrid Graph-Temporal Deep Learning -- Crop Yield Prediction")
print(f"   Encoder={args.encoder}  GNN={args.gnn}  Fusion={args.fusion}  Device={DEVICE}")
print("=" * 70)


# ================================================================== #
# STEP 1 — Raw Data Acquisition
# ================================================================== #
print("\n[Step 1/6] Downloading / generating raw datasets ...")
from src.data.download import download_all

raw = download_all()   # uses synthetic data (no API keys required)
yield_df    = raw["yield"]
soil_df     = raw["soil"]
climate_df  = raw["climate"]
timeseries  = raw["timeseries"]   # (N, T, 7)


# ================================================================== #
# STEP 2 — Preprocessing & Feature Engineering
# ================================================================== #
print("\n[Step 2/6] Preprocessing and building feature matrices ...")
from src.data.preprocess import build_processed_data

proc = build_processed_data(yield_df, soil_df, climate_df, timeseries, save=True)
ds   = proc["datasets"]
arr  = proc["arrays"]
meta = proc["meta"]

train_loader = DataLoader(ds["train"], batch_size=args.batch, shuffle=True,  num_workers=0)
val_loader   = DataLoader(ds["val"],   batch_size=args.batch, shuffle=False, num_workers=0)
test_loader  = DataLoader(ds["test"],  batch_size=args.batch, shuffle=False, num_workers=0)

n_temporal_feats = arr["ts_train"].shape[2]
n_static_feats   = arr["X_train"].shape[1]
n_fields         = meta["n_fields"]


# ================================================================== #
# STEP 3 — Build Spatial Graph
# ================================================================== #
print("\n[Step 3/6] Building spatial field graph ...")
from src.data.graph_builder import build_graph

# Get unique field lat/lon + static features for node initialization
unique_fields_df = meta["merged_df"][["field_id", "latitude", "longitude"]].drop_duplicates("field_id")
lats = unique_fields_df["latitude"].values
lons = unique_fields_df["longitude"].values

# Node features = mean static features per field
static_node_feats = (
    meta["merged_df"]
    .groupby("field_id")[meta["feat_cols"]].mean()
    .reindex(unique_fields_df["field_id"])
    .fillna(0)
    .values
    .astype(np.float32)
)

graph = build_graph(static_node_feats, lats, lons, k=cfg["graph"]["k_neighbors"])
edge_index  = graph["edge_index"].to(DEVICE)
edge_weight = graph["edge_weight"].to(DEVICE)


# ================================================================== #
# STEP 4 — Baseline Models
# ================================================================== #
print("\n[Step 4/6] Training baseline models ...")
from src.models.baselines import LinearRegressionBaseline, RandomForestBaseline

lr_model = LinearRegressionBaseline(alpha=1.0)
lr_res   = lr_model.train(
    arr["X_train"], arr["ts_train"], arr["y_train"],
    arr["X_val"],   arr["ts_val"],   arr["y_val"],
)

rf_model = RandomForestBaseline(n_estimators=200)
rf_res   = rf_model.train(
    arr["X_train"], arr["ts_train"], arr["y_train"],
    arr["X_val"],   arr["ts_val"],   arr["y_val"],
    feat_cols=meta["feat_cols"],
)

lr_test_preds = lr_model.predict(arr["X_test"], arr["ts_test"])
rf_test_preds = rf_model.predict(arr["X_test"], arr["ts_test"])


# ================================================================== #
# STEP 5 — Hybrid GNN Model
# ================================================================== #
gnn_history   = None
gnn_preds     = None
temporal_preds = None

if not args.skip_gnn:
    print("\n[Step 5/6] Training Hybrid Graph-Temporal GNN ...")
    try:
        from src.models.hybrid_model import HybridCropYieldModel
        from src.training.trainer import Trainer

        model = HybridCropYieldModel(
            temporal_input_size = n_temporal_feats,
            static_input_size   = n_static_feats,
            n_graph_nodes       = n_fields,
            temporal_out_dim    = cfg["model"]["embedding_dim"],
            gnn_out_dim         = cfg["model"]["embedding_dim"],
            static_out_dim      = 128,
            gnn_in_dim          = cfg["model"]["embedding_dim"],
            n_heads             = cfg["model"]["n_heads"],
            dropout             = cfg["model"]["dropout"],
            encoder_type        = cfg["model"]["temporal_encoder"],
            gnn_type            = cfg["model"]["gnn_type"],
            fusion              = cfg["model"]["fusion"],
        )

        param_info = model.count_parameters()
        print(f"[Model] Total parameters: {param_info['total']:,}  "
              f"| Trainable: {param_info['trainable']:,}")

        trainer = Trainer(
            model, edge_index, edge_weight, cfg,
            device=DEVICE, use_mlflow=args.mlflow,
            run_name=f"{args.encoder}_{args.gnn}_{args.fusion}",
        )
        train_result = trainer.train(train_loader, val_loader,
                                     checkpoint_name="hybrid_best.pt")
        gnn_history  = train_result["history"]

        # Evaluate on test set
        from src.evaluation.visualize import compute_metrics
        gnn_m, gnn_preds, gnn_true = trainer.evaluate(test_loader)
        print(f"[GNN] Test -> R2={gnn_m['R2']}, MAE={gnn_m['MAE']}, RMSE={gnn_m['RMSE']}")

    except Exception as exc:
        import traceback
        print(f"[GNN] Error: {exc}")
        traceback.print_exc()
        args.skip_gnn = True
else:
    print("\n[Step 5/6] Hybrid GNN skipped (--skip-gnn).")


# ================================================================== #
# STEP 6 — Evaluation & Visualization
# ================================================================== #
print("\n[Step 6/6] Evaluating all models and generating plots ...")

from src.evaluation.visualize import (
    compute_metrics, print_metrics_table,
    plot_pred_vs_actual, plot_residuals, plot_metrics_comparison,
    plot_feature_importance, plot_loss_curves, plot_correlation_heatmap,
    plot_ablation, plot_per_year, save_results_md,
)

# Build predictions dict
test_preds = {
    "LinearRegression": lr_test_preds,
    "RandomForest":     rf_test_preds,
}
if gnn_preds is not None:
    test_preds["HybridGNN"] = gnn_preds

y_test = arr["y_test"]
test_results = {name: compute_metrics(y_test, preds)
                for name, preds in test_preds.items()}

# --- Ablation: add temporal-only and spatial-only stubs ---
# (In full ablation, you'd train separate models;
#  here we approximate with RF and LR as lower bounds)
ablation_results = {
    "LinearRegression": test_results["LinearRegression"],
    "RandomForest":     test_results["RandomForest"],
}
if gnn_preds is not None:
    ablation_results["HybridGNN"] = test_results["HybridGNN"]

print_metrics_table(test_results)

plot_pred_vs_actual(test_preds, y_test)
plot_residuals(test_preds, y_test)
plot_metrics_comparison(test_results)
plot_feature_importance(rf_model.feature_importances(), top_n=20)
plot_correlation_heatmap(meta["merged_df"])
plot_ablation(ablation_results)

if gnn_history is not None:
    plot_loss_curves(gnn_history)

    # Per-year breakdown
    test_years = meta["merged_df"].loc[
        meta["merged_df"]["year"].isin(range(2020, 2023)), "year"
    ].values[:len(y_test)]
    if len(test_years) == len(y_test):
        yr_df = plot_per_year.__module__  # import path sanity
        from src.evaluation.visualize import per_year_metrics
        yr_df = per_year_metrics(y_test, gnn_preds, test_years)
        plot_per_year(yr_df, model_name="HybridGNN")

save_results_md(ablation_results)

# ================================================================== #
# Summary
# ================================================================== #
print("\n" + "=" * 70)
print("   Pipeline complete!")
print("=" * 70)
print(f"   Data CSV      : data/raw/usda_nass/corn_yield.csv")
print(f"   Processed     : data/processed/")
print(f"   Checkpoints   : experiments/checkpoints/")
print(f"   Results MD    : experiments/final_results.md")
print(f"   Plots         : outputs/")
print(f"   Samples used  : {len(yield_df)}")
print(f"   Static feats  : {n_static_feats}")
print(f"   Temporal feats: {n_temporal_feats}")
print(f"   Graph nodes   : {n_fields}")
print("=" * 70 + "\n")
