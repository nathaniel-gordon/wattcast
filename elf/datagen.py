"""Synthetic hourly grid-load series with weather coupling, seasonality, and holidays."""
from __future__ import annotations

import numpy as np
import pandas as pd

HOLIDAYS_MMDD = {(1, 1), (5, 1), (7, 4), (12, 25), (12, 26), (11, 27)}


def generate_load(days: int = 730, seed: int = 42, base_mw: float = 850.0) -> pd.DataFrame:
    """Columns: ts (datetime), load_mw, temp_c, is_holiday."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2024-01-01", periods=days * 24, freq="h")
    doy = idx.dayofyear.to_numpy()
    hour = idx.hour.to_numpy()
    dow = idx.dayofweek.to_numpy()

    season = 12 * np.sin(2 * np.pi * (doy - 105) / 365)          # annual temperature swing
    diurnal = 6 * np.sin(2 * np.pi * (hour - 9) / 24)
    temp = 14 + season + diurnal + rng.normal(0, 1.8, len(idx)).cumsum() * 0.02
    temp = temp - np.linspace(0, temp[-1] - temp[0], len(idx)) * 0.5  # tame drift

    daily_shape = (0.55 + 0.28 * np.exp(-0.5 * ((hour - 8.5) / 2.2) ** 2)
                   + 0.42 * np.exp(-0.5 * ((hour - 18.5) / 2.6) ** 2))
    weekday_factor = np.where(dow < 5, 1.0, 0.86)
    is_holiday = np.array([(m, d) in HOLIDAYS_MMDD for m, d in zip(idx.month, idx.day)])
    holiday_factor = np.where(is_holiday, 0.82, 1.0)

    cdd = np.clip(temp - 20, 0, None)
    hdd = np.clip(8 - temp, 0, None)
    weather_load = 14 * cdd + 9 * hdd

    trend = np.linspace(0, 40, len(idx))                         # slow demand growth
    noise = rng.normal(0, 18, len(idx))
    load = (base_mw * daily_shape * weekday_factor * holiday_factor
            + weather_load + trend + noise)
    return pd.DataFrame({"ts": idx, "load_mw": np.round(load, 2),
                         "temp_c": np.round(temp, 2), "is_holiday": is_holiday.astype(int)})
