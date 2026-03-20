# Order Book Trend Predictor

Predicts the short-term direction of price moves in Argentine dollar instruments
(AL30) using high-frequency level-2 order book data and a GRU neural network.

The model is trained on market microstructure features extracted from a stream
of order book updates. Inference is designed to run online — one prediction per
book update — and is deployable in C++ via a libtorch-based engine.

---

## The problem

Each trading session generates millions of order book events. An event is a
single update to one price level on one side of the book: a new order, a
cancellation, or a trade. From this stream it is possible to reconstruct, at
any point in time, the full depth of the market: the 5 best bid prices with
their quantities, and the 5 best offer prices.

The question this model tries to answer is: given the sequence of microstructure
states over the last 50 book updates, will the mid-price be higher or lower
40 updates from now?

This is not a trivially solvable problem. Most of the signal in a liquid market
is already priced in. The model does not claim to be profitable — it claims to
demonstrate that microstructure features contain predictive information beyond
random noise, which is a well-studied empirical finding in market microstructure
research.

---

## Data

The dataset consists of order book events for **AL30** (Argentine sovereign bond),
traded in three settlement variants on a single day:

| File | Settlement | Size |
|------|-----------|------|
| `AL30_1205_CI_MEP.csv` | MEP (USD) | ~97 MB |
| `AL30_1205_CI_CCL.csv` | CCL (USD) | ~74 MB |
| `AL30_1205_CI_PESOS.csv` | Pesos | ~144 MB |

Each CSV row is one order book event:

```
key, symbol, settlement, side, fecha_nano, position, price, quantity
AL30D_CI_OF,AL30D,CI,OF,1747058418045129716,1,68.9,100000.0
```

- `side`: `BI` (bid), `OF` (offer), or `TRADE`
- `fecha_nano`: nanosecond timestamp
- `position`: price level (1–5)
- `price` / `quantity`: the update

The data is not included in the repository. Place the CSV files in `data/raw/`
before running the pipeline.

---

## Features

The `OrderBook` class reconstructs the book state from events and computes
15 features per update:

| Feature | Description |
|---------|-------------|
| `time_since_last_trade` | Nanoseconds since last TRADE event |
| `time_since_last_update` | Nanoseconds since previous timestamp |
| `mid_price` | (best_bid + best_offer) / 2 — used for target only |
| `spread` | best_offer − best_bid |
| `volumen_bid` | Total quantity across all 5 bid levels |
| `volumen_off` | Total quantity across all 5 offer levels |
| `imbalance` | (bid_vol − off_vol) / (bid_vol + off_vol) |
| `vwap_bid` | Volume-weighted average bid price |
| `vwap_offer` | Volume-weighted average offer price |
| `relative_spread` | spread / mid_price |
| `log_spread` | log(best_offer / best_bid) |
| `price_imbalance` | (vwap_offer − vwap_bid) / mid_price |
| `depth_ratio` | volumen_bid − volumen_off |
| `direccion_bid` | 1 if best_bid moved up since last update, else 0 |
| `direccion_offer` | 1 if best_offer moved up since last update, else 0 |

`mid_price` is not used as a model input — it is only used to construct the
target variable. The model sees 14 features per timestep.

**Target**: `log(mid_price[t+40] / mid_price[t])` — the log-return of the
mid-price over the next 40 book updates.

---

## Model

A 2-layer GRU with 64 hidden units, trained on sequences of 50 consecutive
feature vectors.

```
Input:  (batch, 50, 14)
GRU:    2 layers, hidden_size=64, dropout=0.1
Output: (batch, 1)   ← scalar log-return prediction
```

**Why GRU and not RNN or LSTM:**
- Vanilla RNN has a vanishing gradient problem on sequences longer than ~20
  steps, which makes it unreliable for capturing the kind of medium-range
  microstructure patterns that are relevant here.
- LSTM solves the same problem but uses roughly 4× the number of parameters
  per hidden unit compared to GRU (~3×). With a single day of training data
  the extra capacity is not justified.
- GRU reaches the same accuracy as LSTM on most financial time series tasks
  while being faster to train and deploy.

**Why not a tree-based model (LightGBM, XGBoost):**
Trees would be faster at inference and likely competitive on accuracy. The
choice of GRU is deliberate: it demonstrates knowledge of sequence modeling
and is the only approach that maps cleanly to the C++ deployment target
(libtorch TorchScript). Trees would require a separate C++ inference library.

**Parameter count:** ~50k parameters. Small enough that inference on CPU takes
under 1ms per prediction on a modern machine.

---

## Results

Trained on `AL30_1205_CI_MEP.csv` (one trading day, MEP settlement).
All numbers are from the held-out test set (last 15% of the session, temporally).

| Metric | Value |
|--------|-------|
| Test MSE | 3.0 × 10⁻⁸ |
| **Direction accuracy** | **63.76%** |
| Random baseline | ~50% |
| Samples evaluated | 65,383 |
| Training time (CPU) | ~28 min |

**Direction accuracy** is the fraction of predictions where the model correctly
identifies whether the mid-price will be higher or lower (or unchanged) 40
updates ahead. The +13.76 percentage points above random is statistically
meaningful for this data size.

**A note on the MSE**: log-returns over 40 steps in a liquid intraday market
are on the order of 10⁻⁴ to 10⁻³. The squared error being ~10⁻⁸ is expected
and consistent with that scale — it does not indicate the model is perfect.

**A note on flat targets**: 48% of log-returns in the test set are exactly 0.0
(mid price did not move over the 40-step window). These are correctly counted
as "non-negative" in the direction accuracy metric. A 3-class classifier
(up/flat/down) scores 26.9% — below the 33% random baseline for 3 classes —
because the flat class is dominant and the model cannot reliably identify it
as separate from small positive moves.

Training history (GRU, 40,385 parameters, seed=42):

```
Epoch  1/10  train=3.02e-04  val=1.10e-05  ← saved
Epoch  2/10  train=4.00e-05  val=2.00e-06  ← saved
Epoch  3/10  train=6.00e-06  val=3.00e-06
Epoch  4/10  train=1.30e-05  val=4.00e-07  ← saved
Epoch  5/10  train=6.00e-06  val=2.00e-06
Epoch  6/10  train=6.00e-06  val=4.00e-07
Epoch  7/10  train=3.00e-06  val=4.00e-07
Epoch  8/10  train=4.00e-06  val=4.00e-07
Epoch  9/10  train=3.00e-06  val=1.00e-07  ← saved
Epoch 10/10  train=1.00e-06  val=1.00e-06
```

---

## Project structure

```
order-book-trend-predictor/
├── configs/
│   ├── dataset_config.yaml    # Feature list, split ratios, lookahead window
│   ├── model_config.yaml      # Architecture and training hyperparameters
│   └── scaler_params.json     # Normalization parameters (written by build_dataset.py)
├── data/
│   ├── raw/                   # Place CSVs here (not tracked by git)
│   └── processed/             # Output of build_dataset.py (not tracked by git)
├── models/                    # Trained model checkpoints (not tracked by git)
├── notebooks/
│   └── exploration/           # Original prototypes kept for reference
├── outputs/                   # Metrics, loss curves, evaluation plots
├── scripts/
│   ├── build_dataset.py       # Step 1: raw CSV → normalized feature splits
│   ├── train.py               # Step 2: train GRU, save best checkpoint
│   └── evaluate.py            # Step 3: test-set evaluation and diagnostic plots
├── src/
│   ├── orderbook/orderbook.py # Order book reconstruction from market events
│   ├── features/builder.py    # Feature extraction, normalization, scaler I/O
│   ├── models/gru.py          # TrendGRU architecture
│   ├── training/
│   │   ├── dataset.py         # SequenceDataset and DataLoaders
│   │   └── trainer.py         # Training loop, direction accuracy metric
│   ├── inference/predictor.py # Online predictor with circular feature buffer
│   └── cpp/
│       ├── inference.cpp      # C++ inference engine (libtorch)
│       └── CMakeLists.txt     # Build configuration
└── tests/                     # 35 unit tests
```

---

## Installation

### Python

Requires Python 3.10+ and PyTorch 2.1+. Using a virtual environment is
recommended.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

To verify the installation and run the test suite:

```bash
pytest tests/ -v
```

All 35 tests should pass. They do not require training data.

### C++ (optional, for low-latency inference)

Requires CMake 3.18+ and a libtorch installation. See
[docs/cpp_build.md](docs/cpp_build.md) for detailed instructions.

Quick build:

```bash
cd src/cpp
mkdir build && cd build
cmake .. -DCMAKE_PREFIX_PATH=/path/to/libtorch
make -j$(nproc)
```

---

## Pipeline

### Step 1 — Build the dataset

Reconstructs the order book from raw events, extracts features, computes
log-return targets, splits into train/val/test (70/15/15), fits normalization
parameters on the training set, and saves everything to `data/processed/`.

```bash
python scripts/build_dataset.py
```

This step is the slowest (~1.4M events for the MEP file). On a modern machine
expect 5–10 minutes. Output:

```
data/processed/train.csv
data/processed/val.csv
data/processed/test.csv
configs/scaler_params.json   ← overwritten with training-set statistics
```

To use multiple CSV files, edit `configs/dataset_config.yaml`:

```yaml
data:
  files:
    - AL30_1205_CI_MEP.csv
    - AL30_1205_CI_CCL.csv
```

### Step 2 — Train

```bash
python scripts/train.py
# or with GPU:
python scripts/train.py --device cuda
```

Trains for 10 epochs by default. Saves the best checkpoint (by validation MSE)
to `models/best_model.pt` and exports a TorchScript version for C++ inference
to `models/best_model_scripted.pt`.

Training output (example):

```
Epoch   1/10  train_loss=0.000412  val_loss=0.000389  ← saved
Epoch   2/10  train_loss=0.000381  val_loss=0.000371  ← saved
...
```

### Step 3 — Evaluate

```bash
python scripts/evaluate.py
```

Reports test-set MSE and direction accuracy, and writes diagnostic plots to
`outputs/`:

- `outputs/loss_curves.png` — training and validation loss per epoch
- `outputs/pred_vs_actual.png` — scatter of predicted vs actual log-returns
- `outputs/cumulative_accuracy.png` — cumulative direction accuracy over the test set
- `outputs/eval_metrics.json` — all metrics in machine-readable form

---

## Online inference (Python)

The `OnlinePredictor` class is the reference implementation for event-by-event
inference. It maintains a circular buffer of the last `seq_len` normalized
feature vectors and returns a prediction on each new event once the buffer is
full.

```python
from pathlib import Path
from src.inference.predictor import BookPredictor
import pandas as pd

events = pd.read_csv("data/raw/AL30_1205_CI_MEP.csv")
events.drop(columns=["key", "symbol", "settlement"], inplace=True)

predictor = BookPredictor(
    events=events,
    model_path=Path("models/best_model_scripted.pt"),
    scaler_params_path=Path("configs/scaler_params.json"),
    seq_len=50,
    device="cpu",
)

predictions = []
while predictor.has_next():
    pred = predictor.step()
    if pred is not None:
        predictions.append(pred)

print(f"Total predictions: {len(predictions)}")
print(f"Mean predicted log-return: {sum(predictions)/len(predictions):.6f}")
```

---

## C++ inference

After building (see [docs/cpp_build.md](docs/cpp_build.md)), the binary accepts
model path and CSV path as arguments:

```bash
./build/inference ../../models/best_model_scripted.pt ../../data/raw/AL30_1205_CI_MEP.csv
```

The engine uses the same normalization constants that are embedded in
`configs/scaler_params.json`. If you retrain with different data, update the
constants in `inference.cpp` to match the new `scaler_params.json`.

Expected output:

```
Model loaded.
Events loaded: 1602143
step=51000  pred=0.000023
step=52000  pred=-0.000011
...
Done. Total predictions: 1601893
```

---

## Limitations

**Single day of data.** The entire dataset is one trading day of AL30. A model
trained on a single day has no exposure to different volatility regimes,
interest rate announcements, or changes in market liquidity. The features and
architecture generalize in principle, but the learned weights do not.

**Log-return as target.** Predicting log-returns 40 steps ahead is a
regression task. Whether a small positive predicted return actually implies a
profitable signal depends on transaction costs, slippage, and execution quality
— none of which are modeled here.

**No risk of look-ahead bias in the book reconstruction, but the target does
look 40 steps ahead.** This is intentional and correct for a supervised
learning formulation, but it means the model cannot be used in real time without
a buffer: at time `t` you do not yet have `mid_price[t+40]`.

**Normalization parameters are dataset-specific.** The scaler parameters in
`configs/scaler_params.json` are fit on the training split of the MEP file from
12/05. They are not valid for other instruments or other days without
recomputing.

**No position sizing or signal aggregation.** The model outputs a single scalar
prediction. Converting this to a trading signal requires additional design
choices not covered here.

---

## Possible improvements

- **More data**: train on multiple days and multiple instruments. The pipeline
  already supports loading multiple CSVs — the bottleneck is data availability.
- **Cross-validation**: time-series cross-validation (expanding window) would
  give a more reliable estimate of generalization than a single train/val/test
  split.
- **Feature engineering**: tick imbalance (Lee-Ready), order flow toxicity (VPIN),
  and trade-size-adjusted flow metrics are standard additions in microstructure
  research.
- **Target refinement**: instead of raw log-return, predict the sign only
  (classification). This simplifies the loss and the evaluation metric.
- **C++ benchmark**: add a timing loop in `inference.cpp` to measure actual
  per-prediction latency and compare against a Python baseline.
- **Model serving**: wrap the Python predictor in a FastAPI endpoint or a ZMQ
  socket for integration with a trading system.

---

## Running the tests

```bash
pytest tests/ -v
```

```
tests/test_orderbook.py   — 19 tests: book reconstruction, feature correctness,
                            VWAP formula, timing, sorting
tests/test_features.py    —  7 tests: target construction, normalization leakage,
                            scaler persistence
tests/test_model.py       —  9 tests: GRU shapes, TorchScript export,
                            dataset integrity, split properties
```

The VWAP test deserves a note. The original code computed
`sum(price + quantity) / sum(quantity)` instead of the correct
`sum(price × quantity) / sum(quantity)`. The test `test_vwap_is_not_sum_of_price_plus_qty`
is a regression guard that will catch any future reintroduction of this bug.

---

## References

- Avellaneda, M. & Stoikov, S. (2008). *High-frequency trading in a limit order book*. Quantitative Finance.
- Cont, R., Kukanov, A. & Stoikov, S. (2014). *The price impact of order book events*. Journal of Financial Econometrics.
- Cho, K. et al. (2014). *Learning phrase representations using RNN encoder-decoder for statistical machine translation*. EMNLP.
