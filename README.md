# Hybrid Graph-Temporal Deep Learning for Crop Yield Prediction

A research-grade Python system that predicts crop yield (tons/hectare) by fusing multi-source satellite imagery, climate data, and static agronomic features through a **hybrid BiLSTM + Graph Neural Network architecture**.

---

## Architecture

```
[Input]
  Satellite Time-Series (T=23 × 7 features)   Static Agronomic Features (19)
  NDVI, EVI, LST, soil_moisture, rainfall,     soil N/pH/SOC, field area,
  temperature, ...                             irrigation, climate means, ...
       |                                              |
[BiLSTM / Transformer Encoder]            [Static MLP Encoder]
  Bidirectional LSTM, 2 layers                 Linear -> GELU -> BN
  or Transformer (4-head self-attention)       Output: (B, 128)
  Output: (B, 256)
       |___________________________|
                    |
              [Node Projection]  -> (B, 256)
                    |
           [Graph Neural Network]
           GAT (2-layer, 4-head) or GraphSAGE
           k-NN spatial graph (k=6, Haversine)
           Output: (B, 256)
                    |
           [Fusion: Concat or Gate]
           [h_temporal || h_spatial || h_static]
                    |
            [Regression MLP]
            512 -> 256 -> 128 -> 1
            GELU + BatchNorm + Dropout(0.3)
                    |
            [Yield Prediction (t/ha)]
            Loss: Huber  |  Metrics: R2, MAE, RMSE
```

---

## Project Structure

```
crop_yield_prediction/
├── src/
│   ├── data/
│   │   ├── download.py          # USDA NASS, SoilGrids, ERA5, MODIS downloaders
│   │   ├── preprocess.py        # Feature engineering, normalization, splits
│   │   ├── graph_builder.py     # k-NN spatial graph (Haversine distance)
│   │   └── dataset.py           # PyTorch Dataset (see preprocess.py)
│   ├── models/
│   │   ├── baselines.py         # Linear Regression + Random Forest
│   │   ├── temporal_encoder.py  # BiLSTMEncoder + TemporalTransformerEncoder
│   │   ├── gnn.py               # GAT / GraphSAGE / SimpleMPLayer fallback
│   │   └── hybrid_model.py      # Full fusion architecture
│   ├── training/
│   │   ├── trainer.py           # Train loop, early stopping, MLflow
│   │   └── losses.py            # Huber + MSE losses
│   └── evaluation/
│       └── visualize.py         # All plots + metrics table + results MD
├── training/
│   └── config.yaml              # All hyperparameters
├── data/
│   ├── raw/                     # Downloaded raw data
│   └── processed/               # Normalized tensors + graph
├── experiments/
│   ├── checkpoints/             # Best model .pt files
│   ├── mlflow/                  # MLflow tracking artifacts
│   └── final_results.md         # Auto-generated results table
├── outputs/                     # All plots (PNG)
├── requirements.txt
└── main.py                      # Entry point
```

---

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Full pipeline (BiLSTM + GAT, 60 epochs)
python main.py --mode train

# Quick smoke test (10 epochs)
python main.py --mode train --epochs 10 --batch 64

# Classical baselines only (no PyTorch GNN)
python main.py --mode train --skip-gnn

# Transformer encoder + GraphSAGE + gated fusion
python main.py --mode train --encoder transformer --gnn graphsage --fusion gate

# With MLflow tracking
python main.py --mode train --mlflow
# Then: mlflow ui  (opens localhost:5000)
```

---

## Data Sources

| Dataset | Source | Variables |
|---|---|---|
| MODIS MOD13Q1 | NASA EarthData / GEE | NDVI, EVI (16-day, 250m) |
| MODIS MOD11A2 | NASA EarthData / GEE | LST day/night (8-day, 1km) |
| ERA5-Land | ECMWF / CDS API | Temperature, rainfall, soil moisture |
| SoilGrids 2.0 | ISRIC REST API | Nitrogen, pH, SOC, clay, sand |
| USDA NASS | USDA Quick Stats API | Corn yield (bu/acre, annual) |

> **Note:** All data sources include synthetic fallbacks — the pipeline runs fully without API keys.

### Using Real Data

```python
# USDA NASS API key (free registration at quickstats.nass.usda.gov)
from src.data.download import download_all
raw = download_all(usda_api_key="YOUR_KEY_HERE")

# ERA5 via CDS API (register at cds.climate.copernicus.eu)
raw = download_all(cds_api_key="YOUR_KEY")
```

---

## Configuration (`training/config.yaml`)

Key hyperparameters:

| Parameter | Default | Options |
|---|---|---|
| `temporal_encoder` | `bilstm` | `bilstm`, `transformer` |
| `gnn_type` | `gat` | `gat`, `graphsage` |
| `fusion` | `concat` | `concat`, `gate` |
| `hidden_dim` | `256` | any power of 2 |
| `n_heads` | `4` | GAT attention heads |
| `dropout` | `0.3` | 0.0 - 0.5 |
| `epochs` | `100` | - |
| `patience` | `15` | early stopping |
| `loss` | `huber` | `huber`, `mse` |

---

## Outputs

After running `main.py`, the following files are generated:

| File | Description |
|---|---|
| `outputs/pred_vs_actual.png` | Predicted vs actual scatter (all models) |
| `outputs/residuals.png` | Residual distribution plots |
| `outputs/metrics_comparison.png` | R2/MAE/RMSE bar chart |
| `outputs/feature_importance.png` | Random Forest top-20 feature importances |
| `outputs/correlation_heatmap.png` | Feature correlation matrix |
| `outputs/ablation_study.png` | Ablation comparison (LR vs RF vs Hybrid) |
| `outputs/training_loss.png` | GNN training/validation loss curves |
| `outputs/per_year_metrics.png` | Year-by-year GNN performance |
| `experiments/final_results.md` | Markdown results table |
| `experiments/checkpoints/hybrid_best.pt` | Best GNN checkpoint |

---

## Target Performance Benchmarks

| Metric | RF Baseline | Target (Hybrid) |
|---|---|---|
| R2 | ~0.70-0.75 | > 0.85 |
| MAE | ~0.40 t/ha | < 0.25 t/ha |
| RMSE | ~0.55 t/ha | < 0.35 t/ha |

> Performance improves significantly with real MODIS/ERA5/NASS data vs synthetic.

---

## Technology Stack

- **PyTorch 2.x** — deep learning framework
- **torch_geometric** (optional) — GAT/GraphSAGE (falls back to custom MP-layer)
- **scikit-learn** — baselines, preprocessing, metrics
- **pandas / numpy** — data manipulation
- **matplotlib / seaborn** — visualization
- **MLflow** (optional) — experiment tracking
- **PyYAML** — configuration management

---

## Citation

If you use this code, please cite:

```
Hybrid Graph-Temporal Deep Learning Framework for Crop Yield Prediction
using Multi-source Satellite and Agronomy Data, 2024.



```


# Full pipeline
python main.py --mode train --epochs 60

# Classical baselines only (fast, ~30s)
python main.py --mode train --skip-gnn

# Transformer + GraphSAGE + gated fusion
python main.py --mode train --encoder transformer --gnn graphsage --fusion gate

# With MLflow tracking UI
python main.py --mode train --mlflow
