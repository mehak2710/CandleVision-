<div align="center">

# 📈 CandleVision

An end-to-end research pipeline that turns price history into candlestick images, trains a ResNet-style CNN to predict short-term direction, benchmarks it against LSTM and Transformer baselines, and stress-tests the result with a cost-aware backtest, leakage checks and Grad-CAM explainability.

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-CNN%20%7C%20LSTM%20%7C%20Transformer-EE4C2C?logo=pytorch&logoColor=white)
![Streamlit](https://img.shields.io/badge/Dashboard-Streamlit-FF4B4B?logo=streamlit&logoColor=white)

</div>

---

> **Note on honesty:** most chart-reading models score near chance on a properly split, cost-adjusted test set. This project is built to measure that honestly, not to produce an impressive-looking equity curve. A result near chance, reported with its leakage checks, is a valid outcome.

## Dashboard

<!-- Replace with your own screenshots from a real run (e.g. SPY) -->
| Overview | Backtest |
|---|---|
| ![Overview](docs/overview.png) | ![Backtest](docs/backtest.png) |

| Grad-CAM explainability | Data integrity |
|---|---|
| ![Grad-CAM](docs/gradcam.png) | ![Integrity](docs/integrity.png) |

## Features

| # | Capability |
|---|---|
| 1 | **Data pipeline:** OHLCV from Yahoo Finance (`yfinance`) or crypto exchanges (`ccxt`), CSV caching, bar validation, synthetic fallback for offline use |
| 2 | **Chart generation:** candlestick images from rolling windows with `mplfinance` (axes removed so the model sees shape, not price level) |
| 3 | **Forward-return labels:** `down / flat / up`, with no pattern names claimed |
| 4 | **ResNet-style CNN** classifier on chart images (PyTorch) |
| 5 | **LSTM and Transformer baselines** on raw OHLCV sequences, on identical splits |
| 6 | **Backtesting** on real price action, not just validation accuracy, with a permutation test against random timing |
| 7 | **Grad-CAM** overlays showing which part of each chart drove a prediction |
| 8 | **Class-imbalance and look-ahead checks** run on every pipeline execution |
| 9 | **Streamlit dashboard:** predictions, equity curves, model comparison, attention maps, integrity report |

## How it works

```
OHLCV (yfinance / ccxt)
        │
        ├─► rolling windows ─► mplfinance chart images ─► ResNet CNN ───────────┐
        │                                                                       │
        └─► rolling windows ─► normalised OHLCV sequences ─► LSTM / Transformer ┤
                                                                                │
forward-return labels (down / flat / up) ───────────────────────────────────────┤
                                                                                ▼
        purged chronological split ─► class-weighted training ─► test-set predictions
                                                                                │
                      ┌─────────────────────────────────────────────────────────┤
                      ▼                         ▼                               ▼
        cost-aware backtest         Grad-CAM attention maps       leakage & imbalance checks
        + permutation test                                                      │
                      └─────────────────────────┬───────────────────────────────┘
                                                ▼
                                       Streamlit dashboard
```

## Methodology: what keeps the results honest

- **Labels are forward returns, not pattern names.** A sample is `up` or `down` if the return from the *next bar's open* to the close `H` bars later exceeds ± `k × trailing volatility × √H`; otherwise `flat`. The threshold uses only past data.
- **The backtest matches the label definition.** Signal at the close of bar *t* → fill at the open of *t+1* → exit at the close of *t+H*. Fees and slippage are charged on both sides, and only one position is open at a time (labels overlap, so stacking trades would inflate results).
- **Purged chronological split (60/20/20).** A gap of `H+1` samples separates the segments so training labels never see validation prices. No shuffling, and the test set stays untouched until the final evaluation.
- **Per-window normalisation only.** Sequence features are scaled using the window itself, never global statistics.
- **Integrity checks on every run:** chronological ordering, purge gap, a *truncation test* (features and labels are recomputed after deleting all later data and must match exactly), a check that each chart image uses only its own window's candles, a shuffled-label sanity test, and class balance per split.
- **Baselines that can embarrass the models:** a majority-class predictor, a simple momentum rule, buy-and-hold, and a **permutation test** that shuffles predictions in time, re-runs the backtest 200 times and reports a p-value.
- **Class imbalance:** inverse-frequency class weights in training; macro-F1 and balanced accuracy in evaluation, never accuracy alone.

## Quick start

```bash
# 1. Clone and install
git clone https://github.com/mehak2710/candlevision.git
cd candlevision
python -m venv venv
venv\Scripts\activate            # Windows   (macOS/Linux: source venv/bin/activate)
pip install -r requirements.txt

# 2. Offline smoke test (synthetic data, a few minutes on CPU)
python run_pipeline.py --source synthetic --symbol SYN --max-samples 800 --epochs 6

# 3. Real data
python run_pipeline.py --symbol SPY --source yfinance --interval 1d --period max --max-samples 3000 --epochs 15

# 4. Launch the dashboard
streamlit run app.py
```

Crypto via Yahoo Finance (hourly data is limited to about 730 days):
```bash
python run_pipeline.py --symbol BTC-USD --source yfinance --interval 1h --period 730d --horizon 6
```
Exchange data through `ccxt` is also supported (`pip install ccxt`, then `--source ccxt --symbol BTC/USDT`), but some exchanges are blocked in certain regions.

### Pipeline options

| Flag | Default | Meaning |
|---|---|---|
| `--symbol` | `SPY` | Ticker (`SPY`, `AAPL`, `BTC-USD`, `^NSEI`, ...) |
| `--source` | `yfinance` | `yfinance`, `ccxt` or `synthetic` |
| `--interval` | `1d` | Bar size (`1d`, `1h`, ...) |
| `--window` | `30` | Candles per chart image |
| `--horizon` | `5` | Bars ahead used for the label |
| `--flat-k` | `0.5` | Width of the "flat" band in volatility units |
| `--max-samples` | `3000` | Most recent N samples (limits rendering time) |
| `--epochs` | `15` | Maximum training epochs (early stopping on validation macro-F1) |
| `--conf` | `0.40` | Minimum model confidence to open a trade |
| `--long-only` | off | Disable short signals |
| `--cost-bps`, `--slip-bps` | `5`, `2` | Fee and slippage per side |

## Results

<!-- Replace with YOUR numbers from the test period of a real run. Report them even if they are near chance. -->

| Model | Macro-F1 | Balanced acc. | Net return | Sharpe | Max drawdown | Trades |
|---|---|---|---|---|---|---|
| CNN (chart images) | | | | | | |
| LSTM (OHLCV) | | | | | | |
| Transformer (OHLCV) | | | | | | |
| Momentum rule | | | | | | |
| Majority class | | | | | | |
| Buy & hold | | | | | | |

*Instrument, period, window, horizon and test dates: `<fill in>`. Chance level for macro-F1 on three classes is about 0.33.*

**Reading the results:**
- A macro-F1 close to 0.33 means the model has no real predictive power, whatever its accuracy says.
- A strategy deserves attention only if it beats buy-and-hold **after costs**, has a permutation p-value that is not large, and holds up across more than one instrument and period.
- Grad-CAM shows where the network looked, not why that region predicts price. It is useful for catching models that rely on artefacts such as borders or the volume panel.

## Project structure

```
candlevision/
├── app.py                   # Streamlit dashboard (6 tabs)
├── run_pipeline.py          # data → charts → labels → checks → train → backtest → artifacts
├── requirements.txt
├── .streamlit/config.toml   # dark theme
├── candlevision/
│   ├── data.py              # yfinance / ccxt / synthetic loaders, caching, validation
│   ├── charts.py            # mplfinance candlestick image generation
│   ├── dataset.py           # labeling, sequence features, purged split
│   ├── models.py            # ResNet-style CNN, LSTM, Transformer
│   ├── train.py             # class-weighted training, early stopping
│   ├── backtest.py          # cost-aware backtest + permutation test
│   ├── explain.py           # Grad-CAM + attention-over-time
│   └── checks.py            # look-ahead and imbalance checks
├── tests/test_core.py       # unit tests (backtest, labels, splits)
├── docs/                    # dashboard screenshots
├── data_cache/              # (generated) downloaded price data, git-ignored
└── artifacts/               # (generated) per-run results and weights, git-ignored
```

Run the tests with `python -m pytest -q tests`.

## Tech Stack

| Area | Technology | Used for |
|---|---|---|
| **Language** | Python 3.11 | Whole project |
| **Data** | yfinance, ccxt | Downloading OHLCV for stocks, indices and crypto |
| | pandas, NumPy | Cleaning, rolling windows, labels, features |
| **Chart generation** | mplfinance, Matplotlib, Pillow | Rendering candlestick images for the CNN |
| **Deep learning** | PyTorch, torchvision | ResNet-style CNN, LSTM and Transformer models |
| **Explainability** | pytorch-grad-cam, OpenCV | Grad-CAM heatmaps over chart images |
| **Evaluation** | scikit-learn | Macro-F1, balanced accuracy, confusion matrices, shuffled-label check |
| **Backtesting** | Custom vectorized backtester (pandas, NumPy) | Cost-aware trades, equity curve, Sharpe, drawdown, permutation test |
| **Dashboard** | Streamlit, Plotly | Interactive predictions, equity curves and Grad-CAM overlays |
| **Testing** | pytest | Unit tests for the backtest, labeling and splits |
| **Tooling** | Git, GitHub, venv | Version control and an isolated environment |

## Future Enhancements

- Walk-forward (rolling) retraining and evaluation across market regimes
- Multi-instrument pooled training and cross-asset comparison
- Pretrained `resnet18` backbone as an alternative to the small CNN
- Probability calibration and confidence-based position sizing
- Richer cost model (market impact, borrow costs, liquidity limits)
- CSV loader for fixed, citable datasets
- Automatic multi-instrument report comparing all runs

## Author

**Mehak** · [GitHub @mehak2710](https://github.com/mehak2710)
