import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import shap
from sklearn.metrics import mean_absolute_error, r2_score

FIRE_FEATURES = [
    "upwind_frp_6h",
    "upwind_frp_24h",
    "upwind_frp_48h",
    "upwind_fire_count_24h",
    "advection_weighted_frp",
]

LOCAL_FEATURES = ["hex_lat", "hex_lon", "hour_sin", "hour_cos", "is_weekend"]

MET_FEATURES = [
    "wind_speed_10m",
    "wind_u",
    "wind_v",
    "boundary_layer_height",
    "ventilation_coeff",
    "temperature_2m",
    "relative_humidity_2m",
    "precipitation",
]

ALL_FEATURES = FIRE_FEATURES + LOCAL_FEATURES + MET_FEATURES


class AttributionEngine:
    def __init__(self, model=None):
        self.model = model
        self.explainer = shap.TreeExplainer(model) if model is not None else None

    def train(self, df: pd.DataFrame, save_path: str) -> dict:
        """Train LightGBM with chronological split and monotonic fire constraints."""
        df = df.sort_values("timestamp").reset_index(drop=True)
        split_idx = int(len(df) * 0.8)
        train_df, val_df = df.iloc[:split_idx], df.iloc[split_idx:]

        monotone = [1 if f in FIRE_FEATURES else 0 for f in ALL_FEATURES]

        self.model = lgb.LGBMRegressor(
            n_estimators=500,
            learning_rate=0.04,
            num_leaves=31,
            subsample_for_bin=50000,
            colsample_bytree=0.8,
            monotone_constraints=monotone,
            random_state=42,
        )
        self.model.fit(
            train_df[ALL_FEATURES],
            train_df["pm25"],
            eval_set=[(val_df[ALL_FEATURES], val_df["pm25"])],
            callbacks=[lgb.early_stopping(40, verbose=False)],
        )
        self.explainer = shap.TreeExplainer(self.model)

        preds = self.model.predict(val_df[ALL_FEATURES])
        metrics = {
            "val_mae": round(float(mean_absolute_error(val_df["pm25"], preds)), 2),
            "val_r2": round(float(r2_score(val_df["pm25"], preds)), 3),
        }
        joblib.dump(self.model, save_path)
        return metrics

    @classmethod
    def load(cls, path: str) -> "AttributionEngine":
        return cls(model=joblib.load(path))

    def attribute(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Compute causal counterfactual attribution:
        do(FIRE_FEATURES = 0) vs actual observations + TreeSHAP breakdown.
        """
        X_actual = df[ALL_FEATURES].copy()
        X_no_fire = X_actual.copy()
        X_no_fire[FIRE_FEATURES] = 0.0

        y_actual = np.clip(self.model.predict(X_actual), 5.0, None)
        y_no_fire = np.clip(self.model.predict(X_no_fire), 5.0, None)

        stubble_ugm3 = np.maximum(0.0, y_actual - y_no_fire)
        stubble_pct = np.clip((stubble_ugm3 / y_actual) * 100.0, 0.0, 100.0)
        local_pct = 100.0 - stubble_pct

        shap_vals = self.explainer.shap_values(X_actual)
        fire_idx = [ALL_FEATURES.index(f) for f in FIRE_FEATURES]
        met_idx = [ALL_FEATURES.index(f) for f in MET_FEATURES]
        local_idx = [ALL_FEATURES.index(f) for f in LOCAL_FEATURES]

        out = df.copy()
        out["pred_pm25"] = np.round(y_actual, 1)
        out["counterfactual_no_fire_pm25"] = np.round(y_no_fire, 1)
        out["stubble_ugm3"] = np.round(stubble_ugm3, 1)
        out["stubble_share_pct"] = np.round(stubble_pct, 1)
        out["local_share_pct"] = np.round(local_pct, 1)
        out["shap_fire"] = np.round(shap_vals[:, fire_idx].sum(axis=1), 1)
        out["shap_met_trapping"] = np.round(shap_vals[:, met_idx].sum(axis=1), 1)
        out["shap_local_diurnal"] = np.round(shap_vals[:, local_idx].sum(axis=1), 1)
        return out
