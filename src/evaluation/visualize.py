"""
Sub-Task 8: Metrics & Visualization
Comprehensive evaluation including:
  - Per-year breakdown
  - Ablation study comparison
  - Spatial error map (geopandas-based, with fallback)
  - Attention / loss curves
  - Publication-quality scatter plots
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid", palette="muted", font_scale=1.1)
COLORS = {"LinearRegression": "#ef4444", "RandomForest": "#f97316",
          "TemporalOnly": "#8b5cf6", "SpatialOnly": "#06b6d4",
          "HybridGNN": "#10b981"}


# ------------------------------------------------------------------ #
# Core metrics
# ------------------------------------------------------------------ #

def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    return {
        "R2":   round(float(r2_score(y_true, y_pred)), 4),
        "MAE":  round(float(mean_absolute_error(y_true, y_pred)), 4),
        "RMSE": round(float(np.sqrt(mean_squared_error(y_true, y_pred))), 4),
    }


def per_year_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    years:  np.ndarray,
) -> pd.DataFrame:
    rows = []
    for yr in sorted(np.unique(years)):
        mask = years == yr
        if mask.sum() < 2:
            continue
        m = compute_metrics(y_true[mask], y_pred[mask])
        rows.append({"year": yr, **m})
    return pd.DataFrame(rows)


def print_metrics_table(results: Dict[str, Dict]) -> None:
    print("\n" + "=" * 65)
    print(f"{'Model':<28} {'R2':>8} {'MAE':>8} {'RMSE':>8}")
    print("-" * 65)
    for name, m in results.items():
        print(f"{name:<28} {m['R2']:>8.4f} {m['MAE']:>8.4f} {m['RMSE']:>8.4f}")
    print("=" * 65 + "\n")


# ------------------------------------------------------------------ #
# 1. Actual vs Predicted Scatter
# ------------------------------------------------------------------ #

def plot_pred_vs_actual(
    predictions: Dict[str, np.ndarray],
    y_true:      np.ndarray,
    fname:       str = "pred_vs_actual.png",
) -> None:
    n = len(predictions)
    fig, axes = plt.subplots(1, n, figsize=(6 * n, 5))
    if n == 1:
        axes = [axes]

    for ax, (name, y_pred) in zip(axes, predictions.items()):
        m   = compute_metrics(y_true, y_pred)
        col = COLORS.get(name, "#3b82d4")
        ax.scatter(y_true, y_pred, alpha=0.35, s=12, c=col, edgecolors="none")
        lo  = min(y_true.min(), y_pred.min()) - 0.2
        hi  = max(y_true.max(), y_pred.max()) + 0.2
        ax.plot([lo, hi], [lo, hi], "k--", lw=1.3, label="1:1 line")
        # regression line
        z = np.polyfit(y_true, y_pred, 1)
        ax.plot(np.sort(y_true), np.polyval(z, np.sort(y_true)),
                color=col, lw=1.5, alpha=0.8, label="Trend")
        ax.set_xlabel("Actual Yield (t/ha)")
        ax.set_ylabel("Predicted Yield (t/ha)")
        ax.set_title(f"{name}\nR²={m['R2']}  MAE={m['MAE']}  RMSE={m['RMSE']}")
        ax.legend(fontsize=8)

    fig.suptitle("Predicted vs Actual Crop Yield", fontsize=14, fontweight="bold")
    plt.tight_layout()
    _save(fig, fname)


# ------------------------------------------------------------------ #
# 2. Residual Distribution
# ------------------------------------------------------------------ #

def plot_residuals(
    predictions: Dict[str, np.ndarray],
    y_true:      np.ndarray,
    fname:       str = "residuals.png",
) -> None:
    n = len(predictions)
    fig, axes = plt.subplots(1, n, figsize=(6 * n, 4))
    if n == 1:
        axes = [axes]

    for ax, (name, y_pred) in zip(axes, predictions.items()):
        res = y_true - y_pred
        col = COLORS.get(name, "#7c5cd8")
        sns.histplot(res, bins=40, kde=True, ax=ax, color=col, alpha=0.7)
        ax.axvline(0, color="red", lw=1.2, linestyle="--")
        ax.set_xlabel("Residual (t/ha)")
        ax.set_title(f"{name}\nmu={res.mean():.3f}  sigma={res.std():.3f}")

    plt.tight_layout()
    _save(fig, fname)


# ------------------------------------------------------------------ #
# 3. Metrics Comparison Bar Chart
# ------------------------------------------------------------------ #

def plot_metrics_comparison(
    results: Dict[str, Dict],
    fname:   str = "metrics_comparison.png",
) -> None:
    models = list(results.keys())
    keys   = ["R2", "MAE", "RMSE"]
    x      = np.arange(len(models))
    width  = 0.25
    bar_colors = ["#3b82d4", "#f97316", "#10b981"]

    fig, ax = plt.subplots(figsize=(max(10, len(models) * 2), 5))
    for i, key in enumerate(keys):
        vals = [results[m][key] for m in models]
        bars = ax.bar(x + i * width, vals, width, label=key, color=bar_colors[i], alpha=0.85)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.004,
                    f"{v:.3f}", ha="center", va="bottom", fontsize=7.5)

    ax.set_xticks(x + width)
    ax.set_xticklabels(models, rotation=20, ha="right")
    ax.set_ylabel("Score")
    ax.set_title("Model Performance Comparison (Test Set)", fontweight="bold")
    ax.legend()
    plt.tight_layout()
    _save(fig, fname)


# ------------------------------------------------------------------ #
# 4. Feature Importance (Random Forest)
# ------------------------------------------------------------------ #

def plot_feature_importance(
    importances: Dict[str, float],
    top_n:       int = 20,
    fname:       str = "feature_importance.png",
) -> None:
    items = sorted(importances.items(), key=lambda x: x[1], reverse=True)[:top_n]
    names, vals = zip(*items)

    fig, ax = plt.subplots(figsize=(9, 6))
    pal = sns.color_palette("Blues_r", len(names))
    ax.barh(names[::-1], vals[::-1], color=pal)
    ax.set_xlabel("Importance (Gini)")
    ax.set_title(f"Random Forest - Top {top_n} Feature Importances", fontweight="bold")
    plt.tight_layout()
    _save(fig, fname)


# ------------------------------------------------------------------ #
# 5. Training Loss Curves
# ------------------------------------------------------------------ #

def plot_loss_curves(
    history: Dict[str, List],
    fname:   str = "training_loss.png",
) -> None:
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(14, 4))

    axes[0].plot(epochs, history["train_loss"], label="Train Loss", color="#3b82d4")
    axes[0].plot(epochs, history["val_loss"],   label="Val Loss",   color="#f97316", ls="--")
    axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Huber Loss")
    axes[0].set_title("Training & Validation Loss"); axes[0].legend()

    if "val_r2" in history:
        axes[1].plot(epochs, history["val_r2"],   label="Val R2",   color="#10b981")
        axes[1].plot(epochs, history["val_rmse"], label="Val RMSE", color="#ef4444", ls="--")
        axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("Score")
        axes[1].set_title("Validation Metrics"); axes[1].legend()

    plt.tight_layout()
    _save(fig, fname)


# ------------------------------------------------------------------ #
# 6. Correlation Heatmap
# ------------------------------------------------------------------ #

def plot_correlation_heatmap(
    df:   pd.DataFrame,
    cols: Optional[List[str]] = None,
    fname: str = "correlation_heatmap.png",
) -> None:
    if cols is None:
        cols = [c for c in df.select_dtypes(include=[np.number]).columns
                if c not in ("field_id", "idx")]
    cols = [c for c in cols if c in df.columns][:18]
    corr = df[cols].corr()

    fig, ax = plt.subplots(figsize=(12, 9))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdYlGn",
                linewidths=0.4, ax=ax, vmin=-1, vmax=1, annot_kws={"size": 7})
    ax.set_title("Feature Correlation Heatmap", fontweight="bold")
    plt.tight_layout()
    _save(fig, fname)


# ------------------------------------------------------------------ #
# 7. Per-Year Performance
# ------------------------------------------------------------------ #

def plot_per_year(
    per_year_df: pd.DataFrame,
    model_name:  str = "HybridGNN",
    fname:       str = "per_year_metrics.png",
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, metric in zip(axes, ["R2", "MAE", "RMSE"]):
        ax.plot(per_year_df["year"], per_year_df[metric], marker="o",
                color=COLORS.get(model_name, "#3b82d4"))
        ax.set_xlabel("Year"); ax.set_ylabel(metric)
        ax.set_title(f"{model_name} - {metric} by Year")
    plt.tight_layout()
    _save(fig, fname)


# ------------------------------------------------------------------ #
# 8. Ablation Study Summary
# ------------------------------------------------------------------ #

def plot_ablation(
    ablation_results: Dict[str, Dict],
    fname:            str = "ablation_study.png",
) -> None:
    models = list(ablation_results.keys())
    r2s    = [ablation_results[m]["R2"]   for m in models]
    rmses  = [ablation_results[m]["RMSE"] for m in models]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    colors = [COLORS.get(m, "#6b7280") for m in models]

    bars1 = ax1.bar(models, r2s,   color=colors, alpha=0.85, edgecolor="white")
    ax1.set_ylabel("R2 Score"); ax1.set_title("Ablation Study - R2")
    ax1.set_xticks(range(len(models)))
    ax1.set_xticklabels(models, rotation=20, ha="right")
    for b, v in zip(bars1, r2s):
        ax1.text(b.get_x() + b.get_width()/2, b.get_height() + 0.003,
                 f"{v:.3f}", ha="center", va="bottom", fontsize=9)

    bars2 = ax2.bar(models, rmses, color=colors, alpha=0.85, edgecolor="white")
    ax2.set_ylabel("RMSE (t/ha)"); ax2.set_title("Ablation Study - RMSE")
    ax2.set_xticks(range(len(models)))
    ax2.set_xticklabels(models, rotation=20, ha="right")
    for b, v in zip(bars2, rmses):
        ax2.text(b.get_x() + b.get_width()/2, b.get_height() + 0.002,
                 f"{v:.3f}", ha="center", va="bottom", fontsize=9)

    plt.tight_layout()
    _save(fig, fname)


# ------------------------------------------------------------------ #
# Save helper
# ------------------------------------------------------------------ #

def _save(fig, fname: str) -> None:
    path = OUTPUT_DIR / fname
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[Plot] Saved -> {path}")


# ------------------------------------------------------------------ #
# Save final results markdown
# ------------------------------------------------------------------ #

def save_results_md(
    ablation: Dict[str, Dict],
    path:     str = "experiments/final_results.md",
) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Final Results - Hybrid Graph-Temporal Crop Yield Prediction\n",
        "## Model Comparison (Test Set)\n",
        "| Model | R2 | MAE (t/ha) | RMSE (t/ha) |",
        "|---|---|---|---|",
    ]
    for name, m in ablation.items():
        lines.append(f"| {name} | {m['R2']:.4f} | {m['MAE']:.4f} | {m['RMSE']:.4f} |")

    lines += [
        "\n## Target Benchmarks\n",
        "| Metric | RF Baseline | Target (Hybrid) |",
        "|---|---|---|",
        "| R2   | ~0.70-0.75 | > 0.85 |",
        "| MAE  | ~0.40 t/ha | < 0.25 t/ha |",
        "| RMSE | ~0.55 t/ha | < 0.35 t/ha |",
        "\n*Generated automatically by the pipeline.*\n",
    ]

    with open(path, "w") as f:
        f.write("\n".join(lines))
    print(f"[Results] Saved -> {path}")
