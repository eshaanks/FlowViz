# FlowViz

Fluid-style optical-flow visualizer that uses OpenCV for motion estimation and a lightweight dye/advection effect (Numba on CPU, or PyTorch MPS on Apple GPUs).

## Setup
```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```
Optional: verify MPS is available on Apple silicon:
```bash
python - <<'PY'
import torch
print("MPS available:", torch.backends.mps.is_available())
PY
```

## Run
```bash
python src/flowviz.py
```
- Allows camera access when macOS prompts.
- Window title: `FlowViz 🌌 Fluid Emulsion`. Press `q` to quit.

## Files
- `src/flowviz.py` – captures webcam, computes Farnebäck optical flow, sends it to the renderer.
- `src/effects.py` – dye/advection effect; uses Numba on CPU or PyTorch grid_sample on MPS.
- `src/preprocessing.py` – grayscale + CLAHE normalization.
