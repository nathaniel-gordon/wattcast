"""Smoke test: python tests/test_smoke.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from elf.datagen import generate_load
from elf.model import LoadForecaster, backtest
from elf.report import peak_alerts


def main() -> None:
    df = generate_load(days=200, seed=9)
    assert len(df) == 200 * 24 and df["load_mw"].min() > 0

    bt = backtest(df, n_folds=3, seed=9)
    assert len(bt) == 3
    assert bt["model_mape"].mean() < bt["persistence_mape"].mean(), bt.to_string()
    assert bt["model_mape"].mean() < bt["seasonal_naive_mape"].mean(), bt.to_string()
    assert bt["model_mape"].mean() < 8.0, f"MAPE too high:\n{bt}"

    fc = LoadForecaster(seed=9)
    fc.fit(df)
    fut = fc.forecast(df)
    assert len(fut) == 24 and fut["forecast_mw"].between(100, 3000).all()

    peaks = peak_alerts(fut, df, pct_threshold=50)  # low threshold to force alerts
    assert len(peaks) > 0 and "action" in peaks.columns
    print(f"OK - model MAPE {bt['model_mape'].mean():.2f}% vs seasonal "
          f"{bt['seasonal_naive_mape'].mean():.2f}% | forecast rows={len(fut)}")


if __name__ == "__main__":
    main()


def test_smoke():
    main()
