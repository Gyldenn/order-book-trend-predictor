# Building the C++ inference engine

The C++ binary (`inference`) loads a TorchScript model and runs online
predictions from a CSV file. It requires libtorch (the C++ distribution of
PyTorch) and CMake 3.18+.

---

## 1. Download libtorch

Go to [pytorch.org/get-started/locally](https://pytorch.org/get-started/locally/),
select **LibTorch**, **C++/Java**, your CUDA version (or CPU-only), and Linux.

Example for CPU-only (no CUDA dependency):

```bash
cd src/cpp
wget https://download.pytorch.org/libtorch/cpu/libtorch-cxx11-abi-shared-with-deps-2.1.0%2Bcpu.zip
unzip libtorch-cxx11-abi-shared-with-deps-2.1.0+cpu.zip
# Result: src/cpp/libtorch/
```

The `libtorch/` directory is in `.gitignore` and is never committed.

**Version compatibility**: use the same major PyTorch version that was used to
export the TorchScript model. The Python requirements pin `torch>=2.1`. Check
with:

```bash
python3 -c "import torch; print(torch.__version__)"
```

---

## 2. Build

```bash
cd src/cpp
mkdir -p build && cd build

# Option A: libtorch in src/cpp/libtorch/ (downloaded in step 1)
cmake ..

# Option B: libtorch installed elsewhere
cmake .. -DCMAKE_PREFIX_PATH=/path/to/libtorch

# Option C: set TORCH_DIR environment variable
export TORCH_DIR=/path/to/libtorch
cmake ..
```

Then compile:

```bash
make -j$(nproc)
```

A successful build produces `build/inference` and copies the libtorch shared
libraries next to it (so no `LD_LIBRARY_PATH` manipulation is needed).

---

## 3. Export the TorchScript model

The C++ engine requires a TorchScript (`.pt`) file, not a state dict. This is
exported automatically by `scripts/train.py`:

```bash
python scripts/train.py
# Produces: models/best_model_scripted.pt
```

To export manually from a state dict:

```python
from src.models.gru import TrendGRU
import torch, yaml

with open("configs/model_config.yaml") as f:
    cfg = yaml.safe_load(f)["model"]

model = TrendGRU(**{k: cfg[k] for k in ("input_size","hidden_size","num_layers","dropout","output_size")})
model.load_state_dict(torch.load("models/best_model.pt"))
model.eval()

torch.jit.script(model).save("models/best_model_scripted.pt")
```

---

## 4. Run

```bash
# From src/cpp/build/
./inference ../../models/best_model_scripted.pt ../../data/raw/AL30_1205_CI_MEP.csv
```

Arguments:
1. Path to TorchScript model (`.pt`)
2. Path to a raw market data CSV

Output is printed every 1000 predictions:

```
Model loaded.
Events loaded: 1602143
step=51000  pred=0.000023
step=52000  pred=-0.000011
...
Done. Total predictions: 1601893
```

---

## 5. Keeping normalization in sync

The C++ engine has normalization constants hardcoded in `inference.cpp` (the
`SCALER` array). These must match `configs/scaler_params.json` exactly.

If you retrain with different data, `build_dataset.py` overwrites
`configs/scaler_params.json` with new values. You must then update the `SCALER`
array in `inference.cpp` to match and recompile.

The relevant section in `inference.cpp`:

```cpp
static const ScalerParam SCALER[N_FEATURES] = {
    {0.0f,        1e7f},          // time_since_last_trade
    {0.0f,        1e7f},          // time_since_last_update
    {0.0f,        1.0f},          // spread (not normalized)
    {573690.0f,   515196.0f},     // volumen_bid
    {573690.0f,   515196.0f},     // volumen_off
    ...
};
```

The order matches the 14-feature model input (all features except `mid_price`,
in the same order as `FEATURE_NAMES` in `src/orderbook/orderbook.py`).

---

## Troubleshooting

**`error: 'torch' has not been declared`**
CMake did not find libtorch. Check that `-DCMAKE_PREFIX_PATH` points to the
directory containing `share/cmake/Torch/TorchConfig.cmake`.

**`error while loading shared libraries: libtorch.so`**
The shared libraries were not copied next to the binary. Run from the `build/`
directory where the `.so` files were copied, or set:
```bash
export LD_LIBRARY_PATH=/path/to/libtorch/lib:$LD_LIBRARY_PATH
```

**`RuntimeError: PytorchStreamReader failed`**
The `.pt` file is a state dict, not a TorchScript model. Re-export with
`torch.jit.script(model).save(...)` as shown in step 3.

**Predictions differ between Python and C++**
The most likely cause is a mismatch in normalization parameters. Compare the
`center`/`scale` values in `configs/scaler_params.json` against the `SCALER`
array in `inference.cpp`. Also verify that both are dropping `mid_price`
(feature index 2) from the 15-feature vector before feeding the model.
