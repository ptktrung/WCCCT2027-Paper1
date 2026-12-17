# Beyond Marginal Coverage: Spatial Conformal Graph Imputation Audit (IEEE WCCCT 2027)

Reproducible benchmark for the IEEE WCCCT 2027 (Track 2: Edge Intelligence) paper:
> **Beyond Marginal Coverage: Auditing Spatial Coverage Equity of Conformal Graph Imputation for Edge IoT Sensor Networks**
> Thai Ky Trung Pham. Submitted to the 2027 IEEE 10th World Conference on Computing and Communication Technologies (WCCCT 2027).

The script evaluates the causal profile-centred gated graph diffusion imputer `SLD-UG-P` (adopted unchanged from Pham, Dewi and Le, *Beyond Euclidean Neighbors*, submitted to IAENG IJCS, 2026) with six interval wrappers: `Gaussian`, `SCP`, `ERLT-36`, static Mondrian `M-ERLT`, Stratum-Aware Adaptive Conformal Inference `SA-ACI`, and its one-hour delayed-feedback variant `SA-ACI-D12`. It covers four missingness masks (`MCAR`, zone `MAR`, `BLOCK`, congestion `MNAR`) on the public `METR-LA` and `PEMS-BAY` freeway sensor networks.

---

## 1. Repository Structure

```text
.
├── run_wccct_conformal_audit.py   # Self-contained benchmark, table exporter and figure plotter
├── README.md                      # This setup and reproduction guide
├── requirements.txt               # Core Python dependencies
├── LICENSE                        # MIT licence for the code (not for the datasets)
├── data/                          # Put the public archives here (not redistributed, see Section 3)
│   └── README.md
├── results/                       # Outputs of the 30-seed run reported in the paper
│   ├── wccct2027_conformal_audit.json
│   ├── wccct2027_tables.md
│   └── wccct2027_tables.tex
└── figures/                       # Fig. 1 and Fig. 2 as vector PDF and 300-DPI PNG
    ├── fig1_coverage_disparity.pdf / .png
    └── fig2_mnar_boundary.pdf / .png
```

---

## 2. Environment Setup

```bash
git clone https://github.com/ptktrung/WCCCT2027-Paper1.git
cd WCCCT2027-Paper1
```

Python 3.8+ is supported. The paper run used Python 3.10/3.11 on Windows. The synthetic smoke test in Section 4.2 was also checked on Python 3.13 on Linux.

```bash
python -m venv .venv
# Windows PowerShell:  .\.venv\Scripts\Activate.ps1
# Linux / macOS:       source .venv/bin/activate

pip install --upgrade pip
pip install -r requirements.txt
```

**Optional GPU acceleration (recommended for the 30-seed run).** With an NVIDIA GPU, install PyTorch with CUDA. The batch diffusion products then run on the GPU, while single-step edge latency is still profiled on the CPU.

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu121
```

Quick check:

```bash
python -c "import numpy, scipy, h5py, pandas, matplotlib; print('Core libs OK')"
```

If `torch` is not installed, the script falls back to NumPy/SciPy BLAS on the CPU.

---

## 3. Dataset Preparation

The speed archives are **not** included in this repository. They belong to the DCRNN authors, and `pems-bay.h5` (about 130 MB) exceeds GitHub's file-size limit. Download them from the links in the [DCRNN repository](https://github.com/liyaguang/DCRNN) README and place them in `./data/`:

| Dataset | Speed file | Graph file | Notes |
| :--- | :--- | :--- | :--- |
| **METR-LA** (N = 207) | `data/metr-la.h5` | `data/adj_mx.pkl` | Los Angeles, 4 months, 5-min cadence |
| **PEMS-BAY** (N = 325) | `data/pems-bay.h5` | `data/adj_mx_bay.pkl` | Bay Area, 6 months, 5-min cadence |

* **Adjacency files.** If `adj_mx.pkl` or `adj_mx_bay.pkl` is missing, the script downloads the official files from the DCRNN GitHub repository. Disable this with `--no-auto-download-adj`.
* **Synthetic smoke test.** If the `.h5` files are absent, or if you pass `--synthetic`, the script uses a built-in synthetic network so you can check the whole pipeline. Synthetic numbers are for testing only and do not reproduce the paper.

---

## 4. Running the Benchmark

### 4.1. Full paper reproduction (30 paired seeds, both datasets)

```bash
python run_wccct_conformal_audit.py --data-dir ./data --datasets metr-la pems-bay --seeds 30 --device auto
```

Typical runtime is about 32 minutes on an RTX 3060 GPU (12 GB) for 30 seeds across four masks plus the 10% to 40% sweep on both datasets.

### 4.2. Fast smoke test (synthetic data, about 10 seconds)

```bash
python run_wccct_conformal_audit.py --synthetic --seeds 2 --max-steps 4000
```

### 4.3. Other examples

```bash
# METR-LA only on CPU
python run_wccct_conformal_audit.py --data-dir ./data --datasets metr-la --seeds 30 --device cpu

# Different ACI step size or a two-hour feedback delay (24 steps)
python run_wccct_conformal_audit.py --data-dir ./data --datasets metr-la pems-bay --seeds 30 --gamma-aci 0.02 --feedback-delay 24
```

### 4.4. Command-line arguments

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--data-dir` | `./data` | Folder with `metr-la.h5`, `pems-bay.h5` and the adjacency `.pkl` files |
| `--output-dir` | `./results` | Output folder for JSON, Markdown and LaTeX tables |
| `--figures-dir` | `./figures` | Output folder for PDF and PNG figures (created if missing) |
| `--datasets` | `metr-la pems-bay` | One or both datasets |
| `--seeds` | `30` | Paired random seeds for the primary 20% evaluation |
| `--device` | `auto` | `auto`, `cuda` or `cpu` |
| `--synthetic` | off | Force the synthetic smoke-test network |
| `--max-steps` | none | Cap on time steps for quick debugging |
| `--gamma-aci` | `0.02` | Online `SA-ACI` step size |
| `--feedback-delay` | `12` | Feedback delay in 5-min steps for `SA-ACI-D12` (12 = one hour) |
| `--no-auto-download-adj` | off | Do not download missing adjacency files |

---

## 5. Mapping Outputs to the Paper

| Generated file | Paper component | Contents |
| :--- | :--- | :--- |
| `results/wccct2027_conformal_audit.json` | Table I, Table II and all numbers in the text | Exact metrics per dataset, mask and method (including `SA-ACI-D12`), SLD-UG-P RMSE, core and periphery node counts, paired Wilcoxon tests, CPU latency (mean, p95, p99), state size and FLOPs per step |
| `results/wccct2027_tables.md` | Table I, Table II, Section IV-B diagnostics | Markdown tables plus the `SA-ACI-D12` summary and Wilcoxon p-values |
| `results/wccct2027_tables.tex` | Table I and Table II (LaTeX) | Copy-ready tables. The submitted Word manuscript uses a single-column Table I that adds `SA-ACI-D12` rows, and a Table II without the latency column (latency is reported in Section IV-C). All values come from the JSON file. |
| `figures/fig1_coverage_disparity.*` | Fig. 1 | Core versus peripheral coverage under zone MAR at 20% missingness |
| `figures/fig2_mnar_boundary.*` | Fig. 2 | Pooled coverage and Winkler score across the 10% to 40% MAR and MNAR sweep |

---

## 6. Expected Headline Numbers

On the real archives with `--seeds 30`:

* **Chronological splits (18-step buffers):** METR-LA train 20,563, calibration 6,854, test 6,819, core 134, periphery 73. PEMS-BAY train 31,269, calibration 10,423, test 10,388, core 211, periphery 114.
* **Core-periphery disparity, 20% missingness, ignorable masks (MCAR, MAR, BLOCK):**
  * `SCP`: 2.46 to 3.06 pp (METR-LA), 0.71 to 1.05 pp (PEMS-BAY)
  * `M-ERLT`: 0.17 to 0.27 pp (METR-LA), 0.95 to 1.06 pp (PEMS-BAY)
  * `SA-ACI`: 0.03 to 0.05 pp (METR-LA), 0.02 to 0.06 pp (PEMS-BAY). Wilcoxon against M-ERLT: p ≤ 1.99 × 10⁻⁶ for disparity, p = 1.86 × 10⁻⁹ for Winkler (the smallest value 30 pairs allow)
  * `SA-ACI-D12`: 0.04 to 0.08 pp (METR-LA), 0.02 to 0.09 pp (PEMS-BAY), with intervals 0.8 to 1.7 mph wider than M-ERLT
* **Edge footprint:** METR-LA 173,880 FLOPs/step and 416.4 KB of state, PEMS-BAY 426,400 FLOPs/step and 794.4 KB.

---

## 7. Notes on What the Benchmark Assumes

* **Feedback for SA-ACI.** The per-stratum miscoverage used by the online update is computed from the withheld true speeds of the imputed entries. With zero delay (`SA-ACI`) this is an idealised upper bound. `SA-ACI-D12` releases the same truth one hour later, which models store-and-forward recovery of buffered detector counts. Under real MNAR censoring no ground truth would arrive. The paper states these limits in Sections III-C and IV.
* **Latency and memory.** `benchmark_edge_step_latency` times imputation and interval emission over 2,000 steps after 200 warm-up steps on a 20% MCAR stream. It stores the normalized residuals as a 4,096-point quantile grid, and the reported state sizes count that grid. The scalar alpha update is not timed.
* **Synthetic fallback.** `generate_synthetic_traffic_network` exists only for smoke tests. The real-data path never calls it.

---

## 8. Citation

```bibtex
@inproceedings{pham2027beyondmarginal,
  author    = {Pham, Thai Ky Trung},
  title     = {Beyond Marginal Coverage: Auditing Spatial Coverage Equity of Conformal Graph Imputation for Edge {IoT} Sensor Networks},
  booktitle = {Proc. 2027 IEEE 10th World Conference on Computing and Communication Technologies (WCCCT)},
  year      = {2027},
  note      = {Submitted}
}
```

The datasets and adjacency matrices come from Y. Li, R. Yu, C. Shahabi and Y. Liu, "Diffusion convolutional recurrent neural network: Data-driven traffic forecasting," ICLR 2018. Please cite them as well.
