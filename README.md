# Beyond Marginal Coverage: Spatial Conformal Graph Imputation Audit (IEEE WCCCT 2027)

Reproducible benchmark suite for the IEEE WCCCT 2027 (Track 2: Edge Intelligence) paper:
> **Beyond Marginal Coverage: Auditing Spatial Coverage Equity of Conformal Graph Imputation for Edge IoT Sensor Networks**

This repository evaluates causal profile-centred gated graph diffusion (`SLD-UG-P`) paired with five uncertainty calibration methods (`Gaussian`, `SCP`, `ERLT-36`, static Mondrian `M-ERLT`, and online Stratum-Aware Adaptive Conformal Inference `SA-ACI`, plus 1-hour delayed feedback `SA-ACI-D12`) across `MCAR`, `MAR`, `BLOCK`, and `MNAR` missingness masks on public `METR-LA` and `PEMS-BAY` freeway sensor networks.

---

## 1. Repository Structure

```text
.
├── run_wccct_conformal_audit.py   # Self-contained benchmark, table exporter, and figure plotter
├── README.md                      # This setup and reproduction guide
├── data/                          # Input datasets (see Section 3)
│   ├── metr-la.h5                 # METR-LA 5-minute traffic speeds (N=207, T=34,272)
│   ├── adj_mx.pkl                 # Official DCRNN road-geodesic graph for METR-LA (auto-downloaded if absent)
│   ├── pems-bay.h5                # PEMS-BAY 5-minute traffic speeds (N=325, T=52,116)
│   └── adj_mx_bay.pkl             # Official DCRNN road-geodesic graph for PEMS-BAY (auto-downloaded if absent)
├── results/                       # Generated numerical outputs and tables
│   ├── wccct2027_conformal_audit.json
│   ├── wccct2027_tables.md
│   └── wccct2027_tables.tex
└── figures/                       # Generated IEEE-ready PDF and 300-DPI PNG figures
    ├── fig1_coverage_disparity.pdf
    ├── fig1_coverage_disparity.png
    ├── fig2_mnar_boundary.pdf
    └── fig2_mnar_boundary.png
```

---

## 2. Environment Setup & Library Check

### 2.1. Create Environment and Install Dependencies
Python **3.8+** is supported (tested on Python 3.10/3.11 on Windows and Linux).

```bash
# Optional: create and activate a clean virtual environment
python -m venv .venv

# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

# Install core required libraries
pip install --upgrade pip
pip install numpy scipy h5py pandas matplotlib
```

**Optional GPU Acceleration (Recommended for 30-seed runs):**
If you have an NVIDIA GPU (e.g., RTX 3060), install PyTorch with CUDA so matrix multiplications in `SLD-UG-P` automatically offload to GPU while single-step edge latency remains profiled on CPU:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu121
```

### 2.2. Verify Installed Libraries & Hardware
Run this one-line check before launching the full benchmark:

```bash
python -c "import numpy, scipy, h5py, pandas, matplotlib; print('Core libs OK:', numpy.__version__, scipy.__version__, h5py.__version__); import torch; print('CUDA available:', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU only')"
```

If `torch` is not installed, the script automatically falls back to vectorized NumPy/SciPy BLAS on CPU.

---

## 3. Dataset Preparation

Place the public DCRNN speed archives inside `./data/` (or pass a custom path via `--data-dir`):

| Dataset | Speed File (Required for Paper Numbers) | Graph Adjacency File | Notes |
| :--- | :--- | :--- | :--- |
| **METR-LA** ($N=207$) | `data/metr-la.h5` (or `METR-LA.csv`) | `data/adj_mx.pkl` | Official DCRNN Los Angeles archive (4 months, 5-min cadence). |
| **PEMS-BAY** ($N=325$) | `data/pems-bay.h5` (or `PEMS-BAY.csv`) | `data/adj_mx_bay.pkl` | Official DCRNN Bay Area archive (6 months, 5-min cadence). |

* **Public Source:** Download `metr-la.h5` and `pems-bay.h5` from the official [DCRNN repository](https://github.com/liyaguang/DCRNN) / Google Drive mirror and place them in `./data/`.
* **Automatic Adjacency Download:** If `adj_mx.pkl` or `adj_mx_bay.pkl` is missing from `./data/`, the script automatically downloads the official road-geodesic adjacency pickles from the DCRNN GitHub repository (disable with `--no-auto-download-adj`).
* **Offline / Quick-Test Mode:** If the `.h5` files are not present, or if you pass `--synthetic`, the script runs a realistic spatio-temporal synthetic fallback generator so you can verify the entire pipeline immediately.

---

## 4. Running the Benchmark Script

### 4.1. Full Paper Reproduction (30 Paired Seeds, METR-LA + PEMS-BAY)
This is the exact command used to generate all tables and figures in the manuscript:

```bash
python run_wccct_conformal_audit.py --data-dir ./data --datasets metr-la pems-bay --seeds 30 --device auto
```

*Typical runtime:* ~25–35 minutes on an RTX 3060 GPU (12 GB VRAM) for all 30 paired seeds across 4 masks + the 10%–40% missingness sweep on both datasets.

### 4.2. Fast Smoke Test (Synthetic Data, ~15–30 seconds)
Verify that all libraries, tables, and PDF/PNG figures build cleanly before running the full 30-seed audit:

```bash
python run_wccct_conformal_audit.py --synthetic --seeds 5
```

### 4.3. Run a Single Dataset or Force CPU
```bash
# METR-LA only on CPU
python run_wccct_conformal_audit.py --data-dir ./data --datasets metr-la --seeds 30 --device cpu

# Custom SA-ACI step size or delayed feedback horizon (e.g., 24 steps = 2 hours)
python run_wccct_conformal_audit.py --data-dir ./data --datasets metr-la pems-bay --seeds 30 --gamma-aci 0.02 --feedback-delay 12
```

### 4.4. CLI Arguments Reference

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--data-dir` | `./data` | Folder containing `metr-la.h5`, `pems-bay.h5`, and adjacency `.pkl` files. |
| `--output-dir` | `./results` | Output folder for JSON, Markdown, and LaTeX tables. |
| `--figures-dir` | `./figures` | Output folder for PDF and PNG figures. |
| `--datasets` | `metr-la pems-bay` | One or both datasets to evaluate. |
| `--seeds` | `30` | Number of paired random seeds for the primary 20% evaluation. |
| `--device` | `auto` | Compute backend: `auto`, `cuda`, or `cpu`. |
| `--synthetic` | `False` | Force built-in synthetic spatio-temporal generator. |
| `--max-steps` | `None` | Optional cap on time steps for rapid debugging. |
| `--gamma-aci` | `0.02` | Online `SA-ACI` learning rate $\gamma_{\text{aci}}$. |
| `--feedback-delay` | `12` | Store-and-forward feedback delay in 5-min steps (`12` = 1 hour) for `SA-ACI-D12`. |
| `--no-auto-download-adj` | `False` | Disable automatic download of missing DCRNN `.pkl` adjacency files. |

---

## 5. Mapping Outputs to Paper Tables & Figures

Every artifact written by `run_wccct_conformal_audit.py` maps directly to a manuscript component:

| Generated File | Manuscript Component | Contents |
| :--- | :--- | :--- |
| `results/wccct2027_tables.tex` | **Table I** & **Table II** (LaTeX) | Copy-ready IEEE `table*` (Table I: 20% missingness calibration equity across `Gaussian`, `SCP`, `ERLT-36`, `M-ERLT`, `SA-ACI` with $\Delta\text{PICP}_{90}$ mean $\pm$ SD) and `table` (Table II: 10%–40% `MNAR` sweep & streaming CPU latency). |
| `results/wccct2027_tables.md` | **Table I**, **Table II**, & **Section IV-B Diagnostics** | Markdown tables plus the **1-Hour Delayed Feedback (`SA-ACI-D12`)** summary and paired **Wilcoxon signed-rank $p$-values** (`SA-ACI` vs. `M-ERLT`). |
| `results/wccct2027_conformal_audit.json` | **Full Audit Trail** | Exact floating-point metrics, point `SLD-UG-P` RMSE, core/periphery node counts, paired Wilcoxon tests (`SA-ACI` vs. `SCP` and `M-ERLT`), p95/p99 CPU latency, RAM state footprint (KB), and exact FLOPs/step. |
| `figures/fig1_coverage_disparity.pdf` | **Fig. 1** (Vector PDF + 300-DPI `.png`) | Core ($z_i=0$) vs. Peripheral ($z_i=1$) empirical coverage ($\text{PICP}_{90}$) under Zone-MAR at 20% missingness on `METR-LA` and `PEMS-BAY`. |
| `figures/fig2_mnar_boundary.pdf` | **Fig. 2** (Vector PDF + 300-DPI `.png`) | Two-row plot showing pooled $\text{PICP}_{90}$ (top) and Winkler Score (bottom) across 10%–40% missingness for `MAR` vs. `MNAR`. |

---

## 6. Expected Headline Verification Numbers

When run on the authentic `metr-la.h5` + `adj_mx.pkl` and `pems-bay.h5` + `adj_mx_bay.pkl` archives with `--seeds 30`, you should observe:

* **Chronological Splits (with 90-min / 18-step buffers):**
  * `METR-LA`: Train = 20,563, Cal = 6,854, Test = 6,819 | Core = 134, Periph = 73.
  * `PEMS-BAY`: Train = 31,269, Cal = 10,423, Test = 10,388 | Core = 211, Periph = 114.
* **Spatial Disparity ($\Delta\text{PICP}_{90}$, 20% missingness, ignorable masks `MCAR`/`MAR`/`BLOCK`):**
  * `SCP`: 2.46–3.06 pp (`METR-LA`), 0.71–1.05 pp (`PEMS-BAY`).
  * `M-ERLT` (Static Mondrian): 0.17–0.27 pp (`METR-LA`), 0.95–1.06 pp (`PEMS-BAY`).
  * `SA-ACI` (Ours): **0.03–0.05 pp** (`METR-LA`), **0.02–0.06 pp** (`PEMS-BAY`), Wilcoxon $p \le 1.99 \times 10^{-6}$.
  * `SA-ACI-D12` (1-hr delayed feedback): **0.04–0.08 pp** (`METR-LA`), **0.02–0.09 pp** (`PEMS-BAY`).
* **Edge Resource Footprint:**
  * `METR-LA`: 173,880 FLOPs/step, 416.4 KB state.
  * `PEMS-BAY`: 426,400 FLOPs/step, 794.4 KB state.
