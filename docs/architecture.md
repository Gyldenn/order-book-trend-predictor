# Architecture and design decisions

This document records the non-obvious choices made during development and the
reasoning behind them. The goal is to make the codebase auditable: someone
reviewing this project should be able to understand not just *what* the code
does but *why* it was built this way.

---

## Order book reconstruction

### Event-based vs snapshot-based

The raw data is a stream of incremental updates, not full snapshots. Each event
changes exactly one price level on one side. The `OrderBook` class processes
events in order and maintains the 5-level state.

An alternative would be to reconstruct full snapshots before feeding the model.
This was not done because:
1. It increases memory usage significantly.
2. The model's input is already a sequence of states, so the intermediate
   snapshot representation adds no value.

### Warmup period

The first 200 events are consumed without collecting features. This is necessary
because at startup the book is empty — both sides have zero quantity at all
levels. Features like mid-price, spread, and VWAP are either zero or undefined
during this period, and including them would pollute the training data with
uninformative rows.

The 200-event figure is not tuned precisely; it is a conservative estimate of
how many events are needed for the book to reach a stable state on this
particular dataset. For a different instrument or exchange it would need to be
revisited.

### Re-sorting on every update

After processing all events at the same timestamp, the book is re-sorted: bids
descending, offers ascending. This is O(n log n) with n=5, so it is effectively
O(1). The reason for doing it on every batch rather than maintaining a sorted
structure incrementally is simplicity — with n=5 the overhead is negligible and
the logic is easier to verify.

---

## Feature engineering

### Why these 15 features

The feature set is a standard subset of microstructure features from the
academic literature. They capture four types of information:

1. **Timing**: `time_since_last_trade`, `time_since_last_update` — the rate of
   information arrival is itself informative. A long gap before a trade often
   indicates low activity.

2. **Price**: `mid_price` (for target only), `spread`, `relative_spread`,
   `log_spread` — multiple representations of the same spread allow the model
   to learn the most useful scaling.

3. **Volume and imbalance**: `volumen_bid`, `volumen_off`, `imbalance`,
   `depth_ratio`, `vwap_bid`, `vwap_offer`, `price_imbalance` — order
   imbalance is one of the strongest short-term predictors of price direction
   documented in the literature (Cont, Kukanov & Stoikov, 2014).

4. **Direction**: `direccion_bid`, `direccion_offer` — whether the best price
   on each side moved up or down since the last update. These are binary and
   encode short-term momentum.

### Why mid_price is excluded from model input

The model's target is the log-return of mid-price. Including mid-price as an
input would let the model learn a near-trivial relationship between current
price and future price that is just the level of the price series, not its
direction. All the other features are either scale-invariant (imbalance,
relative spread) or derivatives of price levels (spread, VWAP ratio) that
capture the state of the book rather than the absolute price.

### VWAP formula

VWAP = `sum(price_i × quantity_i) / sum(quantity_i)` for `i` in levels.

The original code used `sum(price_i + quantity_i) / sum(quantity_i)`, which
mixes units (price and quantity are not additive) and produces values that are
not meaningful. The corrected formula is standard and has a unit test
(`test_vwap_is_not_sum_of_price_plus_qty`) to prevent regression.

---

## Normalization

### What is normalized and what is not

Features are normalized when their raw scale would make gradient descent slow
or unstable. Specifically:

| Feature | Scale issue | Normalization |
|---------|------------|---------------|
| `time_since_last_trade` | Nanoseconds (~10⁸–10¹²) | Divide by 10⁷ |
| `time_since_last_update` | Same | Same |
| `volumen_bid`, `volumen_off` | Hundreds of thousands | RobustScaler |
| `price_imbalance` | ~10⁻⁶ | RobustScaler |
| `depth_ratio` | Hundreds of thousands | RobustScaler |

Features that are already bounded or near-unit scale (imbalance ∈ [-1,1],
binary direction flags, log_spread ≈ 0) are left as-is.

### Why normalization is outside the model

The original implementation embedded normalization constants inside the model's
`forward()` method. This has two problems:

1. **Portability**: a model trained on MEP data cannot be reused on CCL data
   without retraining, because the normalization constants are baked in.

2. **Correctness**: the constants were hardcoded from a single computation on
   the full dataset before the train/test split, introducing data leakage.

The new pipeline computes normalization parameters from the training set only,
saves them to `configs/scaler_params.json`, and applies them in the data
loading step. The model receives already-normalized data and does no arithmetic
of its own beyond the GRU and linear layers.

The C++ inference engine reads the same `scaler_params.json` and applies the
same normalization. This guarantees that Python and C++ produce identical
feature vectors from identical raw events.

---

## Model architecture

### Sequence length: 50

The original code used sequences of 100 timesteps. The reduction to 50 is
based on two observations:

1. In a liquid intraday market, the microstructure state 100 updates ago (which
   could be several minutes) contributes very little to predicting the next
   40-step return. The GRU's memory effectively saturates after ~30–50 steps
   for this kind of data.

2. Shorter sequences reduce memory usage and training time by roughly 2×, which
   matters when training on a single machine with a single day of data.

The value 50 was not tuned with a grid search — it is a reasonable default.
With more data, sequence length would be a meaningful hyperparameter to tune.

### Why not batch_size=1

The original training loop used batch_size=1, described as "online-like". This
is a reasonable philosophical choice (it mimics real-time updates) but is
computationally very slow: 436K gradient updates per epoch is workable on GPU
but impractical on CPU for iterating quickly.

The new default is batch_size=256, which trains in the same number of epochs
much faster. The sequences are still ordered temporally (no shuffle), so the
temporal structure of the data is preserved.

In production inference, predictions are generated one at a time as events
arrive. The batch_size is a training detail that does not affect the inference
contract.

### Gradient clipping

`nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)` is applied after
each backward pass. This is standard practice for RNN/GRU training and prevents
the occasional large gradient that can destabilize training when a sequence
contains anomalous events (e.g., a sudden large trade).

---

## Train / validation / test split

The split is strictly temporal: the first 70% of rows become train, the next
15% become validation, and the last 15% become test. No shuffling at any stage.

This is the only correct approach for time-series data. Random splits would
allow the model to "see" future market states during training (through sequences
that overlap across the split boundary), producing optimistically biased metrics
that do not reflect real out-of-sample performance.

The validation set is used for:
1. Early stopping: the best checkpoint is saved when validation MSE improves.
2. Hyperparameter selection (if tuning is performed).

The test set is touched exactly once — during final evaluation in
`scripts/evaluate.py`. It is never used to select hyperparameters or
checkpoints.

---

## C++ inference design

### Buffer-based approach

The GRU expects a full sequence of `seq_len` feature vectors per forward pass.
In the C++ engine, the `std::deque<std::array<float, N_FEATURES>>` acts as a
circular buffer: it discards the oldest entry whenever a new one is pushed, and
produces a prediction once it holds exactly `seq_len` entries.

This matches the Python `OnlinePredictor` exactly. The Python implementation
is the reference: any discrepancy between Python and C++ prediction values
indicates a normalization or feature extraction bug.

### Timestamp precision

Nanosecond timestamps (~1.747 × 10¹⁸) cannot be stored in `float32` without
severe loss of precision. A `float32` has 24 bits of mantissa, giving ~7
significant decimal digits. The timestamps have 19 significant digits.

Storing a timestamp as `float32` effectively rounds it to the nearest ~10¹¹
nanoseconds (~100 seconds), making `time_since_last_update` and
`time_since_last_trade` meaningless.

The fix: timestamps are stored as `int64_t` in the `Event` struct, and the
delta is computed in `int64_t` arithmetic before casting to `float32` for
inclusion in the feature vector. The delta itself is on the order of 10⁵–10⁸
nanoseconds (0.1ms to 100ms), which is well within `float32` range.
