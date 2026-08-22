"""Direct multi-horizon forecaster (1..24h) with calendar/lag/weather features."""
from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

HORIZONS = list(range(1, 25))


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Feature matrix at each time t (predictors only use info available at t)."""
    d = df.copy()
    ts = pd.to_datetime(d["ts"])
    d["hour_sin"] = np.sin(2 * np.pi * ts.dt.hour / 24)
    d["hour_cos"] = np.cos(2 * np.pi * ts.dt.hour / 24)
    d["dow"] = ts.dt.dayofweek
    d["month"] = ts.dt.month
    d["is_weekend"] = (d["dow"] >= 5).astype(int)
    if "is_holiday" not in d:
        d["is_holiday"] = 0
    d["lag_24"] = d["load_mw"].shift(24)
    d["lag_48"] = d["load_mw"].shift(48)
    d["lag_168"] = d["load_mw"].shift(168)
    d["roll_24_mean"] = d["load_mw"].shift(1).rolling(24).mean()
    d["roll_168_mean"] = d["load_mw"].shift(1).rolling(168).mean()
    d["cdd"] = np.clip(d["temp_c"] - 20, 0, None)
    d["hdd"] = np.clip(8 - d["temp_c"], 0, None)
    return d


FEATURES = ["hour_sin", "hour_cos", "dow", "month", "is_weekend", "is_holiday",
            "lag_24", "lag_48", "lag_168", "roll_24_mean", "roll_168_mean",
            "temp_c", "cdd", "hdd"]


class LoadForecaster:
    """One HistGradientBoosting model per horizon (direct strategy)."""

    def __init__(self, seed: int = 42):
        self.seed = seed
        self.models: dict[int, HistGradientBoostingRegressor] = {}

    def fit(self, df: pd.DataFrame) -> None:
        feat = build_features(df)
        for h in HORIZONS:
            y = feat["load_mw"].shift(-h)
            mask = feat[FEATURES].notna().all(axis=1) & y.notna()
            m = HistGradientBoostingRegressor(random_state=self.seed, max_iter=150,
                                              learning_rate=0.08)
            m.fit(feat.loc[mask, FEATURES], y[mask])
            self.models[h] = m

    def forecast(self, df: pd.DataFrame) -> pd.DataFrame:
        """24h-ahead hourly forecast from the last row of df (needs >= 169h history)."""
        feat = build_features(df)
        x = feat[FEATURES].iloc[[-1]]
        if x.isna().any().any():
            raise ValueError("need at least 169 hours of history to forecast")
        last_ts = pd.to_datetime(df["ts"].iloc[-1])
        rows = []
        for h in HORIZONS:
            rows.append({"ts": last_ts + pd.Timedelta(hours=h),
                         "forecast_mw": float(self.models[h].predict(x)[0]), "horizon_h": h})
        return pd.DataFrame(rows)

    def save(self, path: str | Path) -> None:
        joblib.dump(self, Path(path))

    @staticmethod
    def load(path: str | Path) -> "LoadForecaster":
        return joblib.load(Path(path))


def backtest(df: pd.DataFrame, n_folds: int = 6, fold_step_h: int = 7 * 24,
             seed: int = 42) -> pd.DataFrame:
    """Rolling-origin backtest: 24h forecasts vs persistence and seasonal-naive baselines."""
    results = []
    end = len(df) - 24
    origins = [end - i * fold_step_h for i in range(n_folds, 0, -1)]
    for i, origin in enumerate(origins, 1):
        train = df.iloc[:origin]
        actual = df["load_mw"].iloc[origin:origin + 24].to_numpy()
        fc = LoadForecaster(seed=seed)
        fc.fit(train)
        pred = fc.forecast(train)["forecast_mw"].to_numpy()
        naive = np.full(24, train["load_mw"].iloc[-1])
        seasonal = df["load_mw"].iloc[origin - 168:origin - 168 + 24].to_numpy()

        def mape(a, p):
            return float(np.mean(np.abs(a - p) / np.clip(np.abs(a), 1e-9, None)) * 100)

        results.append({"fold": i, "origin_ts": str(df['ts'].iloc[origin]),
                        "model_mape": round(mape(actual, pred), 2),
                        "persistence_mape": round(mape(actual, naive), 2),
                        "seasonal_naive_mape": round(mape(actual, seasonal), 2),
                        "model_rmse": round(float(np.sqrt(np.mean((actual - pred) ** 2))), 1)})
    return pd.DataFrame(results)
