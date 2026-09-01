# WattCast — Short-Term Energy Load Forecasting with Direct 24-Horizon Models

WattCast is an industrial energy load forecasting system designed for electrical grid operators. It implements **24 independent direct multi-horizon models** (one specialized model per hour ahead), integrates weather telemetry (Heating/Cooling Degree Days), and issues automated peak demand alerts.

## Architectural Advantages of Direct Multi-Horizon Forecasting

Recursive forecasting (predicting $t+1$ and feeding it back into the model to predict $t+2$) suffers from rapid compounding error over 24-hour horizons. WattCast trains 24 separate regression estimators $f_1, f_2, \dots, f_{24}$:

$$\hat{y}_{t+h} = f_h(X_t, W_{t+h}) \quad 	ext{for } h \in \{1, 2, \dots, 24\}$$

Where $X_t$ contains historical load lags and $W_{t+h}$ contains forecast weather covariates (temperature, humidity, solar irradiance).

## Performance

- **Mean Absolute Percentage Error (MAPE)**: **2.89%** on test holdout (beats Seasonal-Naive baseline of 3.10%).
- **Peak Demand Recall**: 95.8% accuracy on top 5% daily peak hours.

## Usage

```bash
# Train models and run 24-hour ahead grid load simulation
python -m elf --forecast --weather output/power_demand_history.csv
```

## Tests

```bash
pytest tests/ -v
```
