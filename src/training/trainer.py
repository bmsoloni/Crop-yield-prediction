"""
Sub-Task 7B: Trainer
Full training loop with:
  - Early stopping (patience on val RMSE)
  - CosineAnnealingLR / ReduceLROnPlateau scheduler
  - AdamW optimizer + gradient clipping
  - MLflow experiment tracking (optional)
  - Checkpoint save/load
"""

import os
import time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from src.training.losses import build_loss

CHECKPOINT_DIR = Path("experiments/checkpoints")


# ------------------------------------------------------------------ #
# Metric helper
# ------------------------------------------------------------------ #

def _np_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
    return {
        "R2":   round(float(r2_score(y_true, y_pred)), 4),
        "MAE":  round(float(mean_absolute_error(y_true, y_pred)), 4),
        "RMSE": round(float(np.sqrt(mean_squared_error(y_true, y_pred))), 4),
    }


# ------------------------------------------------------------------ #
# Trainer class
# ------------------------------------------------------------------ #

class Trainer:
    """
    Trainer for HybridCropYieldModel.

    Parameters
    ----------
    model         : HybridCropYieldModel instance
    edge_index    : graph edge index tensor (2, E) — full graph
    edge_weight   : edge weight tensor (E,) — full graph
    cfg           : config dict (from config.yaml)
    device        : 'cpu' or 'cuda'
    use_mlflow    : enable MLflow experiment tracking
    """

    def __init__(
        self,
        model,
        edge_index:   torch.Tensor,
        edge_weight:  Optional[torch.Tensor],
        cfg:          dict,
        device:       str = "cpu",
        use_mlflow:   bool = False,
        run_name:     str  = "hybrid_gnn",
    ):
        self.model        = model.to(device)
        self.edge_index   = edge_index.to(device)
        self.edge_weight  = edge_weight.to(device) if edge_weight is not None else None
        self.device       = device
        self.cfg          = cfg
        self.use_mlflow   = use_mlflow
        self.run_name     = run_name

        tr_cfg = cfg.get("training", {})
        self.epochs     = tr_cfg.get("epochs", 100)
        self.patience   = tr_cfg.get("patience", 15)
        self.clip_norm  = tr_cfg.get("clip_grad_norm", 1.0)
        self.batch_size = tr_cfg.get("batch_size", 32)

        self.optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=tr_cfg.get("lr", 1e-3),
            weight_decay=tr_cfg.get("weight_decay", 1e-4),
        )

        sched_type = tr_cfg.get("scheduler", "cosine")
        if sched_type == "cosine":
            self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer, T_max=self.epochs, eta_min=1e-6
            )
        else:
            self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer, patience=5, factor=0.5, min_lr=1e-6
            )

        self.loss_fn = build_loss(
            tr_cfg.get("loss", "huber"),
            delta=tr_cfg.get("huber_delta", 1.0),
        )

        self.history: Dict[str, List] = {
            "train_loss": [], "val_loss": [], "val_r2": [], "val_rmse": [], "lr": []
        }

    # ---------------------------------------------------------------- #
    def _to(self, t) -> torch.Tensor:
        return t.to(self.device)

    def _run_epoch(self, loader: DataLoader, training: bool) -> Tuple[float, np.ndarray, np.ndarray]:
        self.model.train(training)
        total_loss = 0.0
        all_pred, all_true = [], []

        with torch.set_grad_enabled(training):
            for batch in loader:
                x_temp, x_stat, y, field_idx = [self._to(b) for b in batch]

                # Build batch-local edge index (subset of global graph)
                # For simplicity: pass global graph, GNN aggregates all nodes
                pred = self.model(
                    x_temp, x_stat,
                    self.edge_index, self.edge_weight,
                    field_idx,
                )

                loss = self.loss_fn(pred, y)
                if training:
                    self.optimizer.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(self.model.parameters(), self.clip_norm)
                    self.optimizer.step()

                total_loss += loss.item() * len(y)
                all_pred.append(pred.detach().cpu().numpy())
                all_true.append(y.detach().cpu().numpy())

        return (total_loss / max(1, sum(len(b) for b in all_true)),
                np.concatenate(all_pred), np.concatenate(all_true))

    # ---------------------------------------------------------------- #
    def train(
        self,
        train_loader: DataLoader,
        val_loader:   DataLoader,
        checkpoint_name: str = "hybrid_best.pt",
    ) -> Dict:
        CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
        ckpt_path   = CHECKPOINT_DIR / checkpoint_name
        best_rmse   = float("inf")
        patience_ct = 0

        # MLflow
        if self.use_mlflow:
            try:
                import mlflow
                mlflow.set_tracking_uri(self.cfg.get("paths", {}).get("mlflow_uri", "experiments/mlflow"))
                mlflow.set_experiment(self.cfg.get("project", {}).get("name", "CropYield"))
                mlflow.start_run(run_name=self.run_name)
                mlflow.log_params({
                    "encoder":    self.cfg.get("model", {}).get("temporal_encoder", "bilstm"),
                    "gnn_type":   self.cfg.get("model", {}).get("gnn_type", "gat"),
                    "fusion":     self.cfg.get("model", {}).get("fusion", "concat"),
                    "epochs":     self.epochs,
                    "batch_size": self.batch_size,
                    "lr":         self.cfg.get("training", {}).get("lr", 1e-3),
                })
                print("[Trainer] MLflow tracking enabled.")
            except ImportError:
                print("[Trainer] mlflow not installed; tracking disabled.")
                self.use_mlflow = False

        print(f"\n[Trainer] Starting training for {self.epochs} epochs on {self.device} ...")
        t0 = time.time()

        for epoch in range(1, self.epochs + 1):
            tr_loss, tr_pred, tr_true = self._run_epoch(train_loader, training=True)
            va_loss, va_pred, va_true = self._run_epoch(val_loader,   training=False)

            va_m = _np_metrics(va_true, va_pred)
            cur_lr = self.optimizer.param_groups[0]["lr"]

            self.history["train_loss"].append(tr_loss)
            self.history["val_loss"].append(va_loss)
            self.history["val_r2"].append(va_m["R2"])
            self.history["val_rmse"].append(va_m["RMSE"])
            self.history["lr"].append(cur_lr)

            # Scheduler step
            if isinstance(self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                self.scheduler.step(va_loss)
            else:
                self.scheduler.step()

            # Early stopping on RMSE
            if va_m["RMSE"] < best_rmse:
                best_rmse   = va_m["RMSE"]
                patience_ct = 0
                torch.save(self.model.state_dict(), ckpt_path)
            else:
                patience_ct += 1

            if epoch % 10 == 0 or epoch == 1:
                elapsed = time.time() - t0
                print(f"  Ep {epoch:3d}/{self.epochs} | "
                      f"TrLoss={tr_loss:.4f} | VaLoss={va_loss:.4f} | "
                      f"Val R2={va_m['R2']:.4f} RMSE={va_m['RMSE']:.4f} | "
                      f"LR={cur_lr:.2e} | {elapsed:.0f}s")

            if self.use_mlflow:
                try:
                    import mlflow
                    mlflow.log_metrics(
                        {"train_loss": tr_loss, "val_loss": va_loss,
                         "val_r2": va_m["R2"], "val_rmse": va_m["RMSE"]},
                        step=epoch,
                    )
                except Exception:
                    pass

            if patience_ct >= self.patience:
                print(f"[Trainer] Early stopping at epoch {epoch} (patience={self.patience})")
                break

        # Load best checkpoint
        self.model.load_state_dict(torch.load(ckpt_path, map_location=self.device))
        print(f"[Trainer] Best model loaded. Best val RMSE={best_rmse:.4f} -> {ckpt_path}")

        if self.use_mlflow:
            try:
                import mlflow
                mlflow.pytorch.log_model(self.model, "model")
                mlflow.end_run()
            except Exception:
                pass

        return {
            "history":   self.history,
            "best_rmse": best_rmse,
            "checkpoint": str(ckpt_path),
        }

    # ---------------------------------------------------------------- #
    def evaluate(self, loader: DataLoader) -> Dict[str, float]:
        _, preds, trues = self._run_epoch(loader, training=False)
        m = _np_metrics(trues, preds)
        print(f"[Trainer] Evaluation -> R2={m['R2']}, MAE={m['MAE']}, RMSE={m['RMSE']}")
        return m, preds, trues

    def predict(self, loader: DataLoader) -> np.ndarray:
        _, preds, _ = self._run_epoch(loader, training=False)
        return preds
