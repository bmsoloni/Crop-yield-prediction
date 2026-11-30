"""
Sub-Task 3: Baseline Models
LinearRegressionBaseline and RandomForestBaseline with unified interface.
Input: flattened temporal + static features.
"""

import numpy as np
import pandas as pd
import joblib
import os
from pathlib import Path
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import cross_val_score
from typing import Dict, Any, Optional


CHECKPOINT_DIR = Path("experiments/checkpoints")


def _metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
    return {
        "R2":   round(float(r2_score(y_true, y_pred)), 4),
        "MAE":  round(float(mean_absolute_error(y_true, y_pred)), 4),
        "RMSE": round(float(np.sqrt(mean_squared_error(y_true, y_pred))), 4),
    }


def _flatten(X_static: np.ndarray, X_temporal: np.ndarray) -> np.ndarray:
    """Flatten temporal (N,T,F) and concat with static (N,S) -> (N, T*F+S)."""
    N = X_static.shape[0]
    return np.concatenate([X_temporal.reshape(N, -1), X_static], axis=1)


class LinearRegressionBaseline:
    """Ridge Regression on flattened temporal + static features."""

    def __init__(self, alpha: float = 1.0):
        self.model = Ridge(alpha=alpha)
        self.name  = f"LinearRegression(Ridge alpha={alpha})"

    def train(
        self,
        X_static_train: np.ndarray, X_temp_train: np.ndarray, y_train: np.ndarray,
        X_static_val:   np.ndarray, X_temp_val:   np.ndarray, y_val:   np.ndarray,
        save: bool = True,
    ) -> Dict[str, Any]:
        X_tr = _flatten(X_static_train, X_temp_train)
        X_v  = _flatten(X_static_val,   X_temp_val)
        self.model.fit(X_tr, y_train)

        tr_m = _metrics(y_train, self.model.predict(X_tr))
        va_m = _metrics(y_val,   self.model.predict(X_v))
        self._print(tr_m, va_m)

        if save:
            CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
            joblib.dump(self.model, CHECKPOINT_DIR / "linear_regression.pkl")
        return {"train": tr_m, "val": va_m}

    def predict(self, X_static: np.ndarray, X_temporal: np.ndarray) -> np.ndarray:
        return self.model.predict(_flatten(X_static, X_temporal))

    def evaluate(self, X_static: np.ndarray, X_temporal: np.ndarray, y: np.ndarray) -> Dict:
        return _metrics(y, self.predict(X_static, X_temporal))

    def _print(self, tr_m, va_m):
        print(f"\n[{self.name}]")
        print(f"  Train -> R2={tr_m['R2']}, MAE={tr_m['MAE']}, RMSE={tr_m['RMSE']}")
        print(f"  Val   -> R2={va_m['R2']}, MAE={va_m['MAE']}, RMSE={va_m['RMSE']}")


class RandomForestBaseline:
    """Random Forest Regressor with feature importance support."""

    def __init__(self, n_estimators: int = 300, max_depth: Optional[int] = None,
                 min_samples_leaf: int = 2):
        self.model = RandomForestRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_leaf=min_samples_leaf,
            random_state=42,
            n_jobs=-1,
        )
        self.name           = f"RandomForest(n={n_estimators})"
        self.feature_names_ = None

    def train(
        self,
        X_static_train: np.ndarray, X_temp_train: np.ndarray, y_train: np.ndarray,
        X_static_val:   np.ndarray, X_temp_val:   np.ndarray, y_val:   np.ndarray,
        feat_cols: Optional[list] = None,
        save: bool = True,
    ) -> Dict[str, Any]:
        X_tr = _flatten(X_static_train, X_temp_train)
        X_v  = _flatten(X_static_val,   X_temp_val)

        # Build feature names for importance plot
        N, T, F = X_temp_train.shape
        temp_names = [f"ts_t{t}_f{f}" for t in range(T) for f in range(F)]
        self.feature_names_ = temp_names + (feat_cols or [f"s{i}" for i in range(X_static_train.shape[1])])

        self.model.fit(X_tr, y_train)

        tr_m = _metrics(y_train, self.model.predict(X_tr))
        va_m = _metrics(y_val,   self.model.predict(X_v))
        self._print(tr_m, va_m)

        if save:
            CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
            joblib.dump(self.model, CHECKPOINT_DIR / "random_forest.pkl")
        return {"train": tr_m, "val": va_m}

    def predict(self, X_static: np.ndarray, X_temporal: np.ndarray) -> np.ndarray:
        return self.model.predict(_flatten(X_static, X_temporal))

    def evaluate(self, X_static: np.ndarray, X_temporal: np.ndarray, y: np.ndarray) -> Dict:
        return _metrics(y, self.predict(X_static, X_temporal))

    def feature_importances(self) -> Dict[str, float]:
        names = self.feature_names_ or [f"f{i}" for i in range(len(self.model.feature_importances_))]
        return dict(zip(names, self.model.feature_importances_.round(5)))

    def _print(self, tr_m, va_m):
        print(f"\n[{self.name}]")
        print(f"  Train -> R2={tr_m['R2']}, MAE={tr_m['MAE']}, RMSE={tr_m['RMSE']}")
        print(f"  Val   -> R2={va_m['R2']}, MAE={va_m['MAE']}, RMSE={va_m['RMSE']}")
