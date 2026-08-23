"""Energy Load Forecaster — declarative config-driven entry point.

Usage
-----
    python -m elf run experiments/default.toml   # run from TOML config
    python -m elf demo                           # quick synthetic demo
    python -m elf backtest experiments/default.toml

The TOML config is the *source of truth* for every experiment parameter.
Adding a new experiment is just creating a new .toml file — no code change needed.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def _load_toml(path: Path) -> dict:
    """stdlib tomllib (Python 3.11+) or fallback manual parse."""
    try:
        import tomllib  # noqa: PLC0415
        with open(path, "rb") as f:
            return tomllib.load(f)
    except ImportError:
        # Python < 3.11: minimal inline parser for our simple schema
        cfg: dict = {}
        section: dict = cfg
        for raw in path.read_text(encoding="utf-8").splitlines():
            line = raw.split("#")[0].strip()
            if not line:
                continue
            if line.startswith("["):
                key = line.strip("[]")
                section = cfg.setdefault(key, {})
            elif "=" in line:
                k, _, v = line.partition("=")
                v = v.strip().strip('"')
                try:
                    v = int(v)  # type: ignore[assignment]
                except ValueError:
                    try:
                        v = float(v)  # type: ignore[assignment]
                    except ValueError:
                        pass
                section[k.strip()] = v
        return cfg


def cmd_run(config_path: Path) -> None:
    """Execute the full pipeline defined by a TOML experiment file."""
    from elf.datagen import generate_load  # noqa: PLC0415
    from elf.model import LoadForecaster, backtest  # noqa: PLC0415
    from elf.report import forecast_chart, peak_alerts, write_report  # noqa: PLC0415

    cfg = _load_toml(config_path)
    exp = cfg.get("experiment", {})
    out_dir = ROOT / cfg.get("output", {}).get("dir", "output")
    out_dir.mkdir(parents=True, exist_ok=True)

    seed = int(exp.get("seed", 42))
    days = int(exp.get("days", 730))
    n_folds = int(exp.get("n_folds", 6))
    horizon_h = int(cfg.get("forecast", {}).get("horizon_h", 24))
    peak_pct = float(cfg.get("forecast", {}).get("peak_percentile", 92.5))

    print(f"[experiment] {exp.get('name', config_path.stem)}")
    print(f"[1/5] Generating {days}-day synthetic load series (seed={seed}) …")
    df = generate_load(days=days, seed=seed)
    print(f"      {len(df):,} hourly rows  |  load {df['load_mw'].min():.0f}–{df['load_mw'].max():.0f} MW")

    print(f"[2/5] Rolling-origin backtest ({n_folds} folds) …")
    bt = backtest(df, n_folds=n_folds, seed=seed)
    print(bt.to_string(index=False))

    print("[3/5] Fitting final model on full history …")
    fc = LoadForecaster(seed=seed)
    fc.fit(df)
    fc.save(out_dir / "model.joblib")

    print(f"[4/5] Forecasting next {horizon_h}h + peak alerts …")
    fut = fc.forecast(df)
    peaks = peak_alerts(fut, df)
    thr = float(np.percentile(df["load_mw"], peak_pct))
    print(f"      peak threshold {thr:.0f} MW  →  {len(peaks)} alert hour(s)")

    print("[5/5] Writing chart + report …")
    forecast_chart(df, fut, out_dir / "forecast.png", thr)
    write_report(bt, fut, peaks, out_dir / "forecast_report.md")
    print(f"\nModel MAPE {bt['model_mape'].mean():.2f}% vs seasonal-naive "
          f"{bt['seasonal_naive_mape'].mean():.2f}%  |  report → {out_dir / 'forecast_report.md'}")


def cmd_demo() -> None:
    """Quick demo using the bundled default config."""
    default_cfg = ROOT / "experiments" / "default.toml"
    if not default_cfg.exists():
        # Fallback: create it on-the-fly with defaults
        default_cfg.parent.mkdir(exist_ok=True)
        default_cfg.write_text(
            "[experiment]\nname = \"demo\"\nseed = 42\ndays = 730\nn_folds = 6\n"
            "[output]\ndir = \"output\"\n[forecast]\nhorizon_h = 24\npeak_percentile = 92.5\n",
            encoding="utf-8",
        )
    cmd_run(default_cfg)


def main() -> None:
    p = argparse.ArgumentParser(
        description="Energy Load Forecaster — declarative experiment runner",
        epilog="Example: python -m elf run experiments/default.toml",
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("demo", help="run with the bundled default.toml config")

    run_p = sub.add_parser("run", help="run from a TOML experiment config file")
    run_p.add_argument("config", type=Path, help="path to .toml experiment file")

    bt_p = sub.add_parser("backtest", help="backtest only (no training / output)")
    bt_p.add_argument("config", type=Path, help="path to .toml experiment file")

    args = p.parse_args()

    if args.cmd == "demo":
        cmd_demo()
    elif args.cmd == "run":
        if not args.config.exists():
            print(f"Config not found: {args.config}", file=sys.stderr)
            sys.exit(1)
        cmd_run(args.config)
    elif args.cmd == "backtest":
        from elf.datagen import generate_load  # noqa: PLC0415
        from elf.model import backtest  # noqa: PLC0415

        cfg = _load_toml(args.config)
        exp = cfg.get("experiment", {})
        seed = int(exp.get("seed", 42))
        days = int(exp.get("days", 730))
        n_folds = int(exp.get("n_folds", 6))
        df = generate_load(days=days, seed=seed)
        print(backtest(df, n_folds=n_folds, seed=seed).to_string(index=False))


if __name__ == "__main__":
    main()
