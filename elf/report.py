"""Forecast reporting: peak alerts, demand-response recommendations, chart."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def peak_alerts(forecast: pd.DataFrame, history: pd.DataFrame,
                pct_threshold: float = 92.5) -> pd.DataFrame:
    """Flag forecast hours above the historical percentile; suggest DR actions."""
    threshold = float(np.percentile(history["load_mw"], pct_threshold))
    peaks = forecast[forecast["forecast_mw"] >= threshold].copy()
    peaks["threshold_mw"] = round(threshold, 1)
    peaks["exceed_mw"] = (peaks["forecast_mw"] - threshold).round(1)
    peaks["action"] = np.where(
        peaks["exceed_mw"] > 60, "activate demand-response tier 2 + notify grid ops",
        "pre-cool / shift flexible loads (tier 1)")
    return peaks


def forecast_chart(history: pd.DataFrame, forecast: pd.DataFrame, path: Path,
                   threshold_mw: float | None = None) -> None:
    hist = history.tail(7 * 24)
    fig, ax = plt.subplots(figsize=(12, 4.5))
    ax.plot(pd.to_datetime(hist["ts"]), hist["load_mw"], label="actual (last 7d)",
            color="#4477aa", lw=1.0)
    ax.plot(pd.to_datetime(forecast["ts"]), forecast["forecast_mw"], label="forecast (next 24h)",
            color="#cc3311", lw=1.8)
    if threshold_mw:
        ax.axhline(threshold_mw, color="#ee7733", ls="--", lw=1, label="peak threshold")
    ax.set_ylabel("load (MW)")
    ax.set_title("Grid load: history and 24h forecast")
    ax.legend(loc="upper left")
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def write_report(backtest_df: pd.DataFrame, forecast: pd.DataFrame, peaks: pd.DataFrame,
                 path: Path) -> None:
    beat = (backtest_df["model_mape"] < backtest_df["seasonal_naive_mape"]).mean()
    lines = ["# Load Forecast Report", "",
             f"Backtest (rolling origin, {len(backtest_df)} folds): model MAPE "
             f"**{backtest_df['model_mape'].mean():.2f}%** vs seasonal-naive "
             f"**{backtest_df['seasonal_naive_mape'].mean():.2f}%** vs persistence "
             f"**{backtest_df['persistence_mape'].mean():.2f}%** — model beats seasonal-naive in "
             f"**{beat:.0%}** of folds.", "",
             backtest_df.to_markdown(index=False), "",
             "## Next-24h forecast", "", forecast.to_markdown(index=False), "",
             "## Peak alerts", "",
             peaks.to_markdown(index=False) if len(peaks) else "_No peak-threshold breaches._", ""]
    path.write_text("\n".join(lines), encoding="utf-8")
