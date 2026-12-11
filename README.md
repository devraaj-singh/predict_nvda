# predict_nvda

Simple ML Model to Predict NVDA Stock Price.



## Overview

- Downloads historical NVIDIA (`NVDA`) stock data using `yfinance`.
- Creates a binary `Target` indicating whether tomorrow's closing price is higher than today's.
- Trains a baseline `RandomForestClassifier` on OHLCV features (`Close`, `Volume`, `Open`, `High`, `Low`) and evaluates precision.
- Runs a walk-forward `backtest` starting at row `2500` with a step size of `250`.
- Engineers rolling-window features across horizons `[2, 5, 60, 250, 1000]`:
  - `Close Ratio_{horizon}`: ratio of current `Close` to the rolling average `Close`.
  - `Trend_{horizon}`: rolling sum of prior `Target` values.
- Retrains a `RandomForestClassifier` (`n_estimators=200`, `min_samples_split=50`) with a `0.6` probability threshold and re-evaluates backtest precision.

## Requirements

```bash
pip install yfinance pandas scikit-learn matplotlib jupyter
```

## Usage

Open [predict_nvda.ipynb](predict_nvda.ipynb) in VS Code or Jupyter and run all cells sequentially.
