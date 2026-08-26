# WattCast — Short-Term Energy Load Forecasting

> Predict grid demand before it peaks. WattCast implements production-style short-term load forecasting: 24 direct multi-horizon models (one per hour ahead), weather-coupled features, rolling-origin backtesting against baselines, and peak alerts with demand-response recommendations.

## What WattCast Does

- **Direct multi-horizon forecasting** — 24 independent models, one per hour-ahead horizon
- **Weather coupling** — cooling degree days, heating degree days, temperature x time interactions
- **Rolling-origin backtesting** — no data leakage; validates against persistence and seasonal-naive
- **Peak detection & alerts** — flags forecast peaks with configurable demand-response thresholds
- **TOML config runner** — declarative experiment config; swap datasets and horizons without code changes

## Architecture

```
Load History + Weather Data
    └─> FeatureBuilder      (calendar, weather, lag features)
    └─> DirectForecaster    (24 models x horizon)
    └─> RollingValidator    (walk-forward backtesting)
    └─> BaselineComparator  (persistence, seasonal-naive)
    └─> PeakAlert           (threshold detection + DR recommendations)
    └─> TOMLRunner          (experiments/default.toml config executor)
```

## Quickstart

```bash
python -m elf demo                          # run default experiment
python -m elf run --config experiments/default.toml
```

## Test

```bash
python tests/test_smoke.py
```

---

## 👤 Author & Contact

- **Author**: Nathaniel Gordon
- **Role**: Senior AI & Machine Learning Engineer
- **GitHub**: [github.com/nathaniel-gordon](https://github.com/nathaniel-gordon)
- **Portfolio / Upwork**: [upwork.com/freelancers/~015fe5a704f8943797](https://www.upwork.com/freelancers/~015fe5a704f8943797)
- **Email**: nathanielgordon346@gmail.com
- **Location**: Tallahassee, FL, USA
