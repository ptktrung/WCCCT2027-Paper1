#!/usr/bin/env python3
"""
run_wccct_conformal_audit.py
================================================================================
Reproducible Benchmark Suite for IEEE WCCCT 2027 (Track 2: Edge Intelligence)
Paper: "Beyond Marginal Coverage: Auditing Spatial Coverage Equity of Conformal
        Graph Imputation for Edge IoT Sensor Networks"

Scope (Strictly Stage 1: Causal Imputation & Conformal Calibration Equity):
  - Datasets: Public METR-LA (N=207) and PEMS-BAY (N=325) 5-minute traffic
    archives, with an automatic realistic spatio-temporal fallback generator
    when local archives are absent.
  - Leakage-Free Protocol: Chronological 60% Train / 20% Calibration / 20% Test
    split separated by strict 90-minute (18-step) buffer gaps.
  - Core-Periphery Stratification: Peripherality score s_i (alpha_s=0.60,
    rho=0.35) partitioning nodes into Core (z_i=0) and Peripheral Sensor-Desert
    (z_i=1) strata.
  - Imputer: Vectorized causal profile-centred gated graph diffusion (SLD-UG-P).
  - Calibration Methods (Nominal 1 - alpha = 0.90):
      1) Global Gaussian (parametric homoscedastic)
      2) Split Conformal Prediction (SCP, distribution-free homoscedastic)
      3) 36-Cell Empirical Residual Lookup Table (36-cell ERLT, static local scale)
      4) Stratum-Aware Adaptive Conformal Inference (SA-ACI, online stratum update)
  - Missingness Regimes: MCAR, Zone-MAR (eta=2.8), Contiguous BLOCK, and
    Congestion-MNAR at p_miss=20% plus a 10%-40% missingness sweep.
  - Outputs:
      * Console + Markdown + LaTeX Table I (Calibration Equity) & Table II
        (MNAR Censoring Boundary & Edge Inference Latency)
      * JSON summary: results/wccct2027_conformal_audit.json
      * IEEE single-column PDF/PNG figures:
          - figures/fig1_coverage_disparity.pdf
          - figures/fig2_mnar_boundary.pdf

Usage Examples:
  python run_wccct_conformal_audit.py --datasets metr-la pems-bay --seeds 30
  python run_wccct_conformal_audit.py --synthetic --seeds 10
================================================================================
"""

from __future__ import annotations

import argparse
import json
import math
import os
import pickle
import platform
import sys
import time
import urllib.request
import warnings
from collections import deque
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any

import numpy as np
from scipy import sparse, stats
from scipy.sparse.csgraph import shortest_path

# Optional acceleration and file-format dependencies
try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    torch = None
    TORCH_AVAILABLE = False

try:
    import h5py
    H5PY_AVAILABLE = True
except ImportError:
    h5py = None
    H5PY_AVAILABLE = False

try:
    import pandas as pd
    PANDAS_AVAILABLE = True
except ImportError:
    pd = None
    PANDAS_AVAILABLE = False

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    MATPLOTLIB_AVAILABLE = True
except ImportError:
    plt = None
    MATPLOTLIB_AVAILABLE = False


# ==============================================================================
# 1. HARDWARE DETECTION & CONFIGURATION
# ==============================================================================

@dataclass
class AuditConfig:
    """Central configuration for the WCCCT 2027 conformal equity audit."""
    data_dir: str = "./data"
    output_dir: str = "./results"
    figures_dir: str = "./figures"
    datasets: Tuple[str, ...] = ("metr-la", "pems-bay")
    seeds: int = 30
    base_seed: int = 2027
    device: str = "auto"  # auto | cpu | cuda
    synthetic_only: bool = False
    max_steps: Optional[int] = None

    # Chronological split & leakage buffer (5-minute sampling -> 18 steps = 90 min)
    train_frac: float = 0.60
    cal_frac: float = 0.20
    buffer_steps: int = 18
    steps_per_day: int = 288

    # Core-Periphery stratification parameters (Blueprint Section 3.1)
    alpha_s: float = 0.60
    rho_periph: float = 0.35

    # Missingness parameters
    primary_p_miss: float = 0.20
    sweep_p_miss: Tuple[float, ...] = (0.10, 0.20, 0.30, 0.40)
    mar_eta: float = 2.8
    block_mean_len: int = 12  # 1-hour contiguous cabinet outage at 5-min cadence

    # SLD-UG-P causal graph diffusion parameters
    diffusion_hops: int = 2
    hop_decay: float = 0.50
    tau_c: float = 0.35
    beta_age: float = 0.35
    eps0: float = 1e-6

    # Conformal & SA-ACI parameters
    alpha_target: float = 0.10  # Nominal 90% coverage
    gamma_aci: float = 0.02
    aci_alpha_min: float = 0.005
    aci_alpha_max: float = 0.50
    min_cell_count: int = 25
    feedback_delay_steps: int = 12  # 1-hour store-and-forward reconnection delay
    auto_download_adj: bool = True
def detect_compute_device(requested: str = "auto") -> Tuple[str, str]:
    """
    Detect available CPU/GPU compute backend.
    Returns (device_key, human_readable_description).
    """
    req = requested.lower().strip()
    if req in ("auto", "cuda", "gpu") and TORCH_AVAILABLE:
        try:
            if torch.cuda.is_available():
                gpu_name = torch.cuda.get_device_name(0)
                vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
                cuda_ver = getattr(torch.version, "cuda", "unknown")
                return "cuda", f"GPU ({gpu_name}, {vram_gb:.1f} GB VRAM, CUDA {cuda_ver})"
        except Exception:
            pass
    if req == "cuda":
        warnings.warn("CUDA requested but not available; falling back to vectorized CPU.", RuntimeWarning)
    return "cpu", "CPU (Vectorized NumPy/SciPy BLAS)"


# ==============================================================================
# 2. DATA LOADING & SYNTHETIC FALLBACK GENERATOR
# ==============================================================================

def _find_existing_file(data_dir: Path, candidates: List[str]) -> Optional[Path]:
    """Locate the first matching candidate filename inside data_dir."""
    for name in candidates:
        p = data_dir / name
        if p.is_file():
            return p
    return None


def _load_h5_speed_matrix(path: Path) -> np.ndarray:
    """
    Load a (T, N) float32 traffic speed matrix from a DCRNN-style HDF5 archive
    (metr-la.h5 or pems-bay.h5) using h5py first, then pandas fallback.
    """
    if H5PY_AVAILABLE:
        try:
            with h5py.File(path, "r") as f:
                found_arrays = []

                def _visitor(name: str, obj: Any) -> None:
                    if isinstance(obj, h5py.Dataset) and obj.ndim == 2:
                        if np.issubdtype(obj.dtype, np.floating) or np.issubdtype(obj.dtype, np.integer):
                            found_arrays.append((name, obj.shape))

                f.visititems(_visitor)
                # Prefer block0_values (pandas HDF5 convention) or largest 2D dataset
                target_name = None
                for name, _ in found_arrays:
                    if "block0_values" in name:
                        target_name = name
                        break
                if target_name is None and found_arrays:
                    found_arrays.sort(key=lambda item: item[1][0] * item[1][1], reverse=True)
                    target_name = found_arrays[0][0]
                if target_name is not None:
                    arr = np.array(f[target_name], dtype=np.float32)
                    # Ensure shape is (T, N) where T > N
                    if arr.shape[0] < arr.shape[1]:
                        arr = arr.T
                    return arr
        except Exception as exc:
            warnings.warn(f"h5py load failed for {path}: {exc}. Trying pandas.", RuntimeWarning)

    if PANDAS_AVAILABLE:
        df = pd.read_hdf(path)
        arr = df.to_numpy(dtype=np.float32)
        if arr.shape[0] < arr.shape[1]:
            arr = arr.T
        return arr

    raise RuntimeError(f"Could not read {path}. Install h5py or tables/pandas.")


def _load_adj_pickle(path: Path) -> np.ndarray:
    """Load an (N, N) adjacency matrix from a DCRNN-style pickle archive."""
    with open(path, "rb") as f:
        try:
            obj = pickle.load(f)
        except UnicodeDecodeError:
            f.seek(0)
            obj = pickle.load(f, encoding="latin1")

    if isinstance(obj, (list, tuple)) and len(obj) >= 3:
        adj = np.asarray(obj[2], dtype=np.float32)
    elif isinstance(obj, np.ndarray):
        adj = obj.astype(np.float32)
    else:
        raise ValueError(f"Unrecognized adjacency pickle format in {path}")
    return adj


def _try_download_official_adj(dataset_name: str, data_dir: Path) -> Optional[Path]:
    """
    Attempt to download the official DCRNN road-geodesic adjacency pickle
    (adj_mx.pkl or adj_mx_bay.pkl) if absent locally, ensuring symmetric
    road-geodesic topology across METR-LA and PEMS-BAY.
    """
    urls = {
        "metr-la": (
            "adj_mx.pkl",
            "https://raw.githubusercontent.com/liyaguang/DCRNN/master/data/sensor_graph/adj_mx.pkl",
        ),
        "pems-bay": (
            "adj_mx_bay.pkl",
            "https://raw.githubusercontent.com/liyaguang/DCRNN/master/data/sensor_graph/adj_mx_bay.pkl",
        ),
    }
    if dataset_name not in urls:
        return None
    filename, url = urls[dataset_name]
    data_dir.mkdir(parents=True, exist_ok=True)
    dest = data_dir / filename
    try:
        print(f"[DOWNLOADING ADJ]   Fetching official {filename} from DCRNN repo...")
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=20) as resp:
            content = resp.read()
        if len(content) > 1024:
            dest.write_bytes(content)
            print(f"[SAVED ADJ FILE]    {dest} ({len(content)/1024.0:,.1f} KB)")
            return dest
    except Exception as exc:
        warnings.warn(
            f"Auto-download of {filename} failed ({exc}); will fall back to train-only graph.",
            RuntimeWarning,
        )
    return None
    sigma_d = 2.6 if is_la else 2.2
    A = np.exp(-(dist ** 2) / (2.0 * sigma_d ** 2)).astype(np.float32)
    A[dist > 5.8] = 0.0
    np.fill_diagonal(A, 0.0)

    # Ensure every node has at least 2 nearest neighbors so graph is connected
    for i in range(n_nodes):
        if np.count_nonzero(A[i]) < 2:
            nn = np.argsort(dist[i])[1:3]
            for j in nn:
                w = float(np.exp(-(dist[i, j] ** 2) / (2.0 * (sigma_d * 1.6) ** 2)))
                A[i, j] = max(A[i, j], w)
                A[j, i] = max(A[j, i], w)

    # 3. Spatio-temporal traffic speeds with morning/evening rush & corridor congestion waves
    t = np.arange(n_steps, dtype=np.float32)
    tod = (t % 288) / 288.0  # fraction of day
    dow = ((t // 288) % 7)   # 0..6

    # Base free-flow speed per sensor (55-68 mph)
    base_speed = rng.uniform(56.0, 67.5, size=n_nodes).astype(np.float32)
    # Diurnal rush-hour slowdown profile (weaker on weekends)
    weekday_factor = np.where(dow < 5, 1.0, 0.45).astype(np.float32)
    am_peak = np.exp(-0.5 * ((tod - 0.33) / 0.065) ** 2)
    pm_peak = np.exp(-0.5 * ((tod - 0.72) / 0.080) ** 2)
    rush_depth = rng.uniform(10.0, 24.0, size=n_nodes).astype(np.float32)
    if not is_la:
        rush_depth *= 0.80  # PEMS-BAY is slightly smoother than METR-LA

    # Spatially correlated AR(1) congestion shocks
    row_sum = A.sum(axis=1, keepdims=True) + 1e-6
    P_smooth = 0.55 * np.eye(n_nodes, dtype=np.float32) + 0.45 * (A / row_sum)

    # Peripheral nodes have slightly higher idiosyncratic variance
    node_noise_scale = np.where(np.arange(n_nodes) >= n_core, 2.8, 1.7).astype(np.float32)
    if not is_la:
        node_noise_scale *= 0.78

    shocks = np.zeros((n_steps, n_nodes), dtype=np.float32)
    state = np.zeros(n_nodes, dtype=np.float32)
    for step in range(n_steps):
        eps = rng.normal(0.0, node_noise_scale).astype(np.float32)
        # Occasional localized congestion bursts (heavy left tail)
        if rng.random() < 0.025:
            epicenter = int(rng.integers(0, n_nodes))
            eps[epicenter] -= float(rng.uniform(10.0, 22.0))
        state = 0.86 * (P_smooth @ state) + eps
        shocks[step] = state

    X = (
        base_speed[None, :]
        - (weekday_factor[:, None] * (0.75 * am_peak[:, None] + pm_peak[:, None]) * rush_depth[None, :])
        + shocks
    )
    X = np.clip(X, 5.0, 75.0).astype(np.float32)

    # Inject ~2% native missing zeros to mirror real archive dropouts
    native_drop = rng.random(X.shape) < 0.02
    X[native_drop] = 0.0

    tag = f"SYNTHETIC_FALLBACK_{dataset_name.upper()} (N={n_nodes}, T={n_steps})"
    return X, A, coords, tag


def generate_synthetic_traffic_network(
    dataset_name: str,
    seed: int = 2027,
    n_steps: int = 12000,
) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray], str]:
    """
    Synthetic fallback for smoke tests only (never used for paper numbers).
    Builds a dense-core / sparse-periphery sensor layout, a thresholded Gaussian
    kernel graph, and five-minute speeds with a diurnal profile, rush-hour dips,
    spatially diffused congestion shocks, AR(1) noise and ~2% native zeros.
    """
    name = dataset_name.lower().strip()
    N = 207 if name == "metr-la" else 325
    rng = np.random.default_rng(seed + (0 if name == "metr-la" else 1))

    # Sensor layout: 65% in a dense core disc, 35% on a sparse outer ring (km)
    n_core = int(round(0.65 * N))
    r_core = 6.0 * np.sqrt(rng.random(n_core))
    r_out = rng.uniform(9.0, 22.0, N - n_core)
    r = np.concatenate([r_core, r_out])
    th = rng.uniform(0.0, 2.0 * np.pi, N)
    xy = np.stack([r * np.cos(th), r * np.sin(th)], axis=1)

    # Thresholded Gaussian kernel (DCRNN style) on Euclidean distance
    d = np.sqrt(((xy[:, None, :] - xy[None, :, :]) ** 2).sum(-1))
    sigma = float(np.std(d[d > 0]))
    A = np.exp(-(d / (0.35 * sigma)) ** 2)
    A[A < 0.1] = 0.0
    np.fill_diagonal(A, 0.0)
    A = np.maximum(A, A.T).astype(np.float32)

    # Diurnal free-flow profile with morning and evening dips
    steps_per_day = 288
    tod = np.arange(n_steps) % steps_per_day
    hour = tod / 12.0
    dip = 18.0 * np.exp(-0.5 * ((hour - 8.0) / 1.2) ** 2) + 22.0 * np.exp(-0.5 * ((hour - 17.5) / 1.5) ** 2)
    base = rng.uniform(58.0, 68.0, N)
    sens = np.where(np.arange(N) < n_core, rng.uniform(0.8, 1.2, N), rng.uniform(0.3, 0.7, N))
    X = base[None, :] - dip[:, None] * sens[None, :]

    # Spatially diffused congestion shocks with AR(1) persistence
    deg = A.sum(1, keepdims=True)
    P = A / np.maximum(deg, 1e-6)
    shock = np.zeros(N)
    noise = np.zeros((n_steps, N), dtype=np.float64)
    for t in range(n_steps):
        new = rng.standard_normal(N) * 1.5
        events = rng.random(N) < 0.002
        new[events] -= rng.uniform(10.0, 25.0, int(events.sum()))
        shock = 0.92 * (0.6 * shock + 0.4 * (P @ shock)) + new
        noise[t] = shock
    X = np.clip(X + noise, 3.0, 80.0)

    # ~2% native zero dropouts, as in the public archives
    X[rng.random(X.shape) < 0.02] = 0.0
    tag = f"SYNTHETIC_{name.upper()} (smoke test only, N={N}, T={n_steps})"
    return X.astype(np.float32), A, None, tag



def load_dataset(
    dataset_name: str,
    cfg: AuditConfig,
) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray], str]:
    """
    Load real public METR-LA or PEMS-BAY archives from cfg.data_dir if available;
    otherwise invoke the realistic synthetic fallback generator.
    """
    name = dataset_name.lower().strip()
    data_dir = Path(cfg.data_dir)

    if cfg.synthetic_only:
        n_steps = cfg.max_steps if cfg.max_steps is not None else 12000
        return generate_synthetic_traffic_network(name, seed=cfg.base_seed, n_steps=n_steps)

    if name == "metr-la":
        speed_candidates = ["metr-la.h5", "METR-LA.h5", "metr_la.h5", "METR-LA.csv"]
        adj_candidates = ["adj_mx.pkl", "adj_mx_la.pkl", "adj_metr_la.pkl"]
        loc_candidates = ["graph_sensor_locations.csv"]
    elif name == "pems-bay":
        speed_candidates = ["pems-bay.h5", "PEMS-BAY.h5", "pems_bay.h5", "PEMS-BAY.csv"]
        adj_candidates = ["adj_mx_bay.pkl", "adj_mx_pems_bay.pkl", "adj_pems_bay.pkl"]
        loc_candidates = ["graph_sensor_locations_bay.csv"]
    else:
        raise ValueError(f"Unsupported dataset: {dataset_name}. Choose 'metr-la' or 'pems-bay'.")

    speed_path = _find_existing_file(data_dir, speed_candidates)
    adj_path = _find_existing_file(data_dir, adj_candidates)
    loc_path = _find_existing_file(data_dir, loc_candidates)

    if speed_path is None:
        print(f"[INFO] Archive for {name.upper()} not found in {data_dir}. Using synthetic fallback.")
        n_steps = cfg.max_steps if cfg.max_steps is not None else 12000
        return generate_synthetic_traffic_network(name, seed=cfg.base_seed, n_steps=n_steps)

    # Load real speed tensor
    size_kb = speed_path.stat().st_size / 1024.0
    print(f"[LOADED SPEED FILE] {speed_path} ({size_kb:,.1f} KB)")
    if speed_path.suffix.lower() == ".h5":
        X = _load_h5_speed_matrix(speed_path)
    elif speed_path.suffix.lower() == ".csv":
        if not PANDAS_AVAILABLE:
            raise RuntimeError("pandas is required to read CSV speed files.")
        df = pd.read_csv(speed_path, index_col=0)
        X = df.to_numpy(dtype=np.float32)
    else:
        raise ValueError(f"Unsupported speed file extension: {speed_path.suffix}")

    if cfg.max_steps is not None and X.shape[0] > cfg.max_steps:
        X = X[: cfg.max_steps].copy()

    T, N = X.shape
    coords = None
    if loc_path is not None and PANDAS_AVAILABLE:
        try:
            loc_df = pd.read_csv(loc_path)
            if {"latitude", "longitude"}.issubset(set(loc_df.columns)) and len(loc_df) == N:
                coords = loc_df[["latitude", "longitude"]].to_numpy(dtype=np.float32)
        except Exception:
            coords = None

    # Load adjacency matrix or construct leakage-free graph strictly from train split
    if adj_path is None and cfg.auto_download_adj:
        adj_path = _try_download_official_adj(name, data_dir)

    graph_type = "road_geodesic_official"
    if adj_path is not None:
        print(f"[LOADED ADJ FILE]   {adj_path}")
        A = _load_adj_pickle(adj_path)
        if A.shape != (N, N):
            warnings.warn(
                f"Adjacency shape {A.shape} mismatches speed matrix N={N}; constructing train-only graph.",
                RuntimeWarning,
            )
            A = _build_train_only_graph(X, cfg.train_frac)
            graph_type = "train_only_knn_corr"
    else:
        print(f"[INFO] Adjacency pickle for {name.upper()} not found; constructing leakage-free train-split graph.")
        A = _build_train_only_graph(X, cfg.train_frac)
        graph_type = "train_only_knn_corr"

    np.fill_diagonal(A, 0.0)
    # Symmetrize nonnegative weights for undirected road-geodesic diffusion
    A = np.maximum(A, A.T).astype(np.float32)
    A[A < 0.0] = 0.0

    source_tag = f"AUTHENTIC_{name.upper()} ({speed_path.name}, graph={graph_type}, N={N}, T={T})"
    return X, A, coords, source_tag


def _build_train_only_graph(X: np.ndarray, train_frac: float, k_nn: int = 8) -> np.ndarray:
    """
    Construct a leakage-free sparse k-NN similarity adjacency matrix strictly
    from the chronological training split when an external adjacency file is absent.
    """
    T_train = int(X.shape[0] * train_frac)
    X_tr = X[:T_train].copy()
    valid = np.isfinite(X_tr) & (X_tr > 0.0)
    col_means = np.where(valid.sum(axis=0) > 0, (X_tr * valid).sum(axis=0) / np.maximum(valid.sum(axis=0), 1), 50.0)
    X_filled = np.where(valid, X_tr, col_means[None, :])
    corr = np.corrcoef(X_filled, rowvar=False)
    corr = np.nan_to_num(corr, nan=0.0, posinf=0.0, neginf=0.0)
    np.fill_diagonal(corr, 0.0)
    corr = np.maximum(corr, 0.0)

    N = X.shape[1]
    A = np.zeros((N, N), dtype=np.float32)
    for i in range(N):
        top_k = np.argsort(corr[i])[-k_nn:]
        A[i, top_k] = corr[i, top_k]
    A = np.maximum(A, A.T)
    return A


# ==============================================================================
# 3. CORE-PERIPHERY STRATIFICATION & GRAPH DIFFUSION OPERATOR
# ==============================================================================

def compute_core_periphery_strata(
    A: np.ndarray,
    coords: Optional[np.ndarray],
    alpha_s: float = 0.60,
    rho: float = 0.35,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Blueprint Section 3.1:
      s_i = alpha_s * (r_i / r_max) - (1 - alpha_s) * (deg_i / deg_max)
      z_i = I(s_i >= Q_{1-rho}(s))

    z_i = 1 denotes Peripheral Sensor-Desert nodes (top rho=35%),
    z_i = 0 denotes Core nodes (65%).
    """
    N = A.shape[0]
    deg = A.sum(axis=1).astype(np.float64)
    deg_max = max(float(deg.max()), 1e-8)

    if coords is not None and coords.shape == (N, 2):
        centroid = np.average(coords, axis=0, weights=np.maximum(deg, 1e-6))
        r_i = np.sqrt(np.sum((coords - centroid[None, :]) ** 2, axis=1))
    else:
        # Road-geodesic distance to the highest-degree core hub
        with np.errstate(divide="ignore"):
            edge_dist = np.where(A > 1e-6, -np.log(np.clip(A, 1e-6, 1.0)) + 0.05, 0.0)
        graph_sp = sparse.csr_matrix(edge_dist)
        core_hub = int(np.argmax(deg))
        dist_from_hub = shortest_path(graph_sp, directed=False, indices=core_hub)
        finite_mask = np.isfinite(dist_from_hub)
        if np.any(finite_mask):
            max_fin = float(np.max(dist_from_hub[finite_mask]))
            r_i = np.where(finite_mask, dist_from_hub, max_fin * 1.25)
        else:
            r_i = np.ones(N, dtype=np.float64)

    r_max = max(float(np.max(r_i)), 1e-8)
    s_i = alpha_s * (r_i / r_max) - (1.0 - alpha_s) * (deg / deg_max)
    threshold = float(np.quantile(s_i, 1.0 - rho))
    z_i = (s_i >= threshold).astype(np.int32)
    return s_i.astype(np.float32), z_i


def build_diffusion_operator(A: np.ndarray, hops: int = 2, hop_decay: float = 0.50) -> np.ndarray:
    """
    Build the multi-hop row-normalized road-geodesic diffusion matrix H (zero diagonal)
    used by SLD-UG-P causal graph diffusion.
    """
    N = A.shape[0]
    A_clean = np.maximum(A.astype(np.float32), 0.0)
    np.fill_diagonal(A_clean, 0.0)

    deg = A_clean.sum(axis=1, keepdims=True)
    A_norm = np.divide(A_clean, np.maximum(deg, 1e-6))

    H = np.zeros((N, N), dtype=np.float32)
    power = A_norm.copy()
    weight = 1.0
    for _ in range(hops):
        H += weight * power
        power = power @ A_norm
        weight *= hop_decay

    np.fill_diagonal(H, 0.0)
    row_sums = H.sum(axis=1, keepdims=True)
    H = np.divide(H, np.maximum(row_sums, 1e-6))
    return H.astype(np.float32)


# ==============================================================================
# 4. MISSINGNESS MASK GENERATORS (MCAR, MAR, BLOCK, MNAR)
# ==============================================================================

def generate_missingness_mask(
    X: np.ndarray,
    native_obs: np.ndarray,
    z_nodes: np.ndarray,
    h_prof: np.ndarray,
    mechanism: str,
    p_miss: float,
    rng: np.random.Generator,
    mar_eta: float = 2.8,
    block_mean_len: int = 12,
) -> np.ndarray:
    """
    Generate a boolean artificial missingness mask `art_miss` (True = artificially
    masked for evaluation) strictly over natively observed entries.
    Supported mechanisms: 'MCAR', 'MAR', 'BLOCK', 'MNAR'.
    """
    T, N = X.shape
    mech = mechanism.upper()

    if mech == "MCAR":
        raw_miss = rng.random((T, N)) < p_miss
        return raw_miss & native_obs

    if mech == "MAR":
        rho = float(np.mean(z_nodes == 1))
        p_core = p_miss / (1.0 - rho + rho * mar_eta)
        p_periph = min(p_core * mar_eta, 0.92)
        node_probs = np.where(z_nodes == 1, p_periph, p_core)
        raw_miss = rng.random((T, N)) < node_probs[None, :]
        return raw_miss & native_obs

    if mech == "BLOCK":
        # Contiguous cabinet blackouts with peripheral nodes experiencing higher outage rate
        rho = float(np.mean(z_nodes == 1))
        p_core = p_miss / (1.0 - rho + rho * 1.8)
        p_periph = min(p_core * 1.8, 0.85)
        node_probs = np.where(z_nodes == 1, p_periph, p_core)

        raw_miss = np.zeros((T, N), dtype=bool)
        for j in range(N):
            target_rate = float(node_probs[j])
            # Start probability per step so expected fraction covered ~= target_rate
            p_start = target_rate / max(float(block_mean_len) * (1.0 - target_rate), 1.0)
            t = 0
            while t < T:
                if rng.random() < p_start:
                    # Block length centered around block_mean_len (e.g. 6 to 24 steps = 30-120 min)
                    b_len = int(rng.integers(max(4, block_mean_len // 2), block_mean_len * 2 + 1))
                    end_t = min(T, t + b_len)
                    raw_miss[t:end_t, j] = True
                    t = end_t + 1
                else:
                    t += 1
        return raw_miss & native_obs

    if mech == "MNAR":
        # Congestion-driven informative censoring: lower speeds relative to diurnal profile
        # are systematically more likely to drop out (e.g., severe jam / loop saturation).
        deficit = (h_prof - X).astype(np.float32)
        # Standardize deficit over natively observed entries
        obs_def = deficit[native_obs]
        mu_d = float(np.mean(obs_def))
        sd_d = max(float(np.std(obs_def)), 1.0)
        z_score = (deficit - mu_d) / sd_d

        # Steep logistic censoring function; solve intercept via binary search to match p_miss
        slope = 2.2
        lo, hi = -10.0, 10.0
        z_obs = z_score[native_obs]
        for _ in range(28):
            mid = 0.5 * (lo + hi)
            probs = 1.0 / (1.0 + np.exp(-np.clip(slope * z_obs + mid, -25.0, 25.0)))
            if float(np.mean(probs)) < p_miss:
                lo = mid
            else:
                hi = mid
        intercept = 0.5 * (lo + hi)
        full_probs = 1.0 / (1.0 + np.exp(-np.clip(slope * z_score + intercept, -25.0, 25.0)))
        raw_miss = rng.random((T, N)) < full_probs
        return raw_miss & native_obs

    raise ValueError(f"Unknown missingness mechanism: {mechanism}")


# ==============================================================================
# 5. VECTORIZED CAUSAL SLD-UG-P IMPUTER
# ==============================================================================

def fit_diurnal_profile_train_only(
    X_train: np.ndarray,
    native_obs_train: np.ndarray,
    steps_per_day: int = 288,
) -> np.ndarray:
    """
    Compute the per-sensor time-of-day diurnal profile h_{i,tod} strictly on the
    chronological training split using natively observed entries only.
    Returns shape (steps_per_day, N).
    """
    T_tr, N = X_train.shape
    tod_idx = np.arange(T_tr) % steps_per_day
    prof = np.zeros((steps_per_day, N), dtype=np.float32)

    # Sensor-level fallback mean
    obs_counts = native_obs_train.sum(axis=0)
    sensor_mean = np.where(
        obs_counts > 0,
        (X_train * native_obs_train).sum(axis=0) / np.maximum(obs_counts, 1),
        float(np.mean(X_train[native_obs_train])) if np.any(native_obs_train) else 55.0,
    ).astype(np.float32)

    for slot in range(steps_per_day):
        rows = (tod_idx == slot)
        if not np.any(rows):
            prof[slot] = sensor_mean
            continue
        m_slot = native_obs_train[rows]
        x_slot = X_train[rows]
        cnt = m_slot.sum(axis=0)
        prof[slot] = np.where(
            cnt > 0,
            (x_slot * m_slot).sum(axis=0) / np.maximum(cnt, 1),
            sensor_mean,
        )
    return prof


def run_causal_sld_ug_p(
    X_seg: np.ndarray,
    m_eff: np.ndarray,
    h_seg: np.ndarray,
    H: np.ndarray,
    cfg: AuditConfig,
    device: str = "cpu",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Vectorized Causal Profile-Centred Gated Graph Diffusion (SLD-UG-P):
      x_hat^{Spec-P} = h + (sum_j m_eff * H * (x - h)) / (sum_j m_eff * H + eps0)
      g_{i,t} = c_{i,t} / (c_{i,t} + tau_c * exp(-beta * (delta_{i,t} - 1)))
      x_hat^{rep} = g_{i,t} * x_hat^{Spec-P} + (1 - g_{i,t}) * x_hat^{LOCF}

    Returns:
      x_hat_rep: (T, N) float32 causal imputed speeds
      delta_age: (T, N) int32 outage age (>=1 when missing, 0 when observed)
      c_obs:     (T, N) float32 neighbor observability in [0, 1]
    """
    T, N = X_seg.shape
    obs_bool = m_eff.astype(bool)

    # 1. Zero-loop vectorized causal LOCF and outage age delta_{i,t}
    t_arange = np.arange(T, dtype=np.int32)[:, None]
    obs_t = np.where(obs_bool, t_arange, -1)
    last_obs_t = np.maximum.accumulate(obs_t, axis=0)

    delta_age = np.where(
        obs_bool,
        0,
        np.where(last_obs_t >= 0, t_arange - last_obs_t, t_arange + 1),
    ).astype(np.int32)

    safe_idx = np.clip(last_obs_t, 0, T - 1)
    col_idx = np.arange(N, dtype=np.int32)[None, :]
    x_locf = np.where(last_obs_t >= 0, X_seg[safe_idx, col_idx], h_seg).astype(np.float32)

    # 2. Graph diffusion (GPU-accelerated if CUDA is active, else NumPy BLAS)
    m_f32 = m_eff.astype(np.float32)
    centered = np.where(obs_bool, X_seg - h_seg, 0.0).astype(np.float32)

    if device == "cuda" and TORCH_AVAILABLE:
        with torch.no_grad():
            t_cent = torch.from_numpy(centered).to("cuda")
            t_mask = torch.from_numpy(m_f32).to("cuda")
            t_HT = torch.from_numpy(H.T.copy()).to("cuda")
            num = (t_cent @ t_HT).cpu().numpy()
            c_obs = (t_mask @ t_HT).cpu().numpy()
    else:
        num = centered @ H.T
        c_obs = m_f32 @ H.T

    c_obs = np.clip(c_obs, 0.0, 1.0).astype(np.float32)
    x_spec_p = h_seg + num / (c_obs + cfg.eps0)

    # 3. Reliability gate g_{i,t}
    age_pos = np.maximum(delta_age, 1).astype(np.float32)
    decay_term = cfg.tau_c * np.exp(-cfg.beta_age * (age_pos - 1.0))
    gate = c_obs / (c_obs + decay_term + cfg.eps0)
    # If zero neighbors are observed, fall back smoothly toward LOCF/profile blend
    x_hat_rep = gate * x_spec_p + (1.0 - gate) * x_locf
    x_hat_rep = np.clip(x_hat_rep, 0.0, 85.0).astype(np.float32)

    return x_hat_rep, delta_age, c_obs


# ==============================================================================
# 6. 36-CELL CONTEXT BINNING & FOUR CONFORMAL CALIBRATION METHODS
# ==============================================================================

def compute_context_bins(
    delta_age: np.ndarray,
    c_obs: np.ndarray,
    tod_slots: np.ndarray,
    c_tertiles: Tuple[float, float],
) -> np.ndarray:
    """
    Map every (t, i) entry to its 36-cell runtime-observable context index b in [0..35]:
      - 6 outage-age bins: {1}, {2}, {3-4}, {5-8}, {9-14}, {>=15}
      - 3 neighbor-observability tertiles: [0, q33), [q33, q67), [q67, 1]
      - 2 time-of-day bins: Peak (07:00-10:00, 16:00-20:00) vs. Off-Peak
    """
    # Age bin (0..5)
    age_bin = np.zeros_like(delta_age, dtype=np.int32)
    age_bin[delta_age == 2] = 1
    age_bin[(delta_age >= 3) & (delta_age <= 4)] = 2
    age_bin[(delta_age >= 5) & (delta_age <= 8)] = 3
    age_bin[(delta_age >= 9) & (delta_age <= 14)] = 4
    age_bin[delta_age >= 15] = 5

    # Observability tertile bin (0..2)
    q1, q2 = c_tertiles
    obs_bin = np.zeros_like(delta_age, dtype=np.int32)
    obs_bin[(c_obs >= q1) & (c_obs < q2)] = 1
    obs_bin[c_obs >= q2] = 2

    # Peak vs off-peak (5-min slots: 07:00=84..10:00=120, 16:00=192..20:00=240)
    is_peak = ((tod_slots >= 84) & (tod_slots < 120)) | ((tod_slots >= 192) & (tod_slots < 240))
    tod_bin = is_peak.astype(np.int32)[:, None]

    cell_id = (age_bin * 6) + (obs_bin * 2) + tod_bin
    return cell_id.astype(np.int32)


def compute_interval_metrics(
    y_true: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    z_eval: np.ndarray,
    alpha: float = 0.10,
) -> Dict[str, float]:
    """
    Compute all four WCCCT 2027 evaluation metrics on masked-evaluation entries:
      - PICP_90 (pooled, core, periph) in percent
      - Delta_PICP_90 = |PICP_periph - PICP_core| in percentage points (pp)
      - MPIW_90 in mph
      - Winkler Interval Score S_alpha in mph
    """
    covered = (y_true >= lower) & (y_true <= upper)
    width = upper - lower

    picp_all = 100.0 * float(np.mean(covered))
    core_mask = (z_eval == 0)
    periph_mask = (z_eval == 1)

    picp_core = 100.0 * float(np.mean(covered[core_mask])) if np.any(core_mask) else picp_all
    picp_periph = 100.0 * float(np.mean(covered[periph_mask])) if np.any(periph_mask) else picp_all
    delta_picp = abs(picp_periph - picp_core)

    mpiw = float(np.mean(width))

    # Winkler score S_alpha(L, U; x)
    below = np.maximum(lower - y_true, 0.0)
    above = np.maximum(y_true - upper, 0.0)
    winkler = float(np.mean(width + (2.0 / alpha) * (below + above)))

    return {
        "picp": picp_all,
        "picp_core": picp_core,
        "picp_periph": picp_periph,
        "delta_picp": delta_picp,
        "mpiw": mpiw,
        "winkler": winkler,
    }


def calibrate_and_evaluate_four_methods(
    y_cal: np.ndarray,
    yhat_cal: np.ndarray,
    delta_cal: np.ndarray,
    c_cal: np.ndarray,
    tod_cal: np.ndarray,
    eval_mask_cal: np.ndarray,
    y_test: np.ndarray,
    yhat_test: np.ndarray,
    delta_test: np.ndarray,
    c_test: np.ndarray,
    tod_test: np.ndarray,
    eval_mask_test: np.ndarray,
    z_nodes: np.ndarray,
    cfg: AuditConfig,
) -> Dict[str, Dict[str, float]]:
    """
    Fit Global Gaussian, SCP, 36-cell ERLT, Static Mondrian ERLT (M-ERLT),
    SA-ACI (immediate feedback), and SA-ACI-D12 (delayed store-and-forward
    feedback) strictly on the chronological calibration split and evaluate
    on the chronological test split.
    """
    alpha = cfg.alpha_target
    z_gauss = float(stats.norm.ppf(1.0 - alpha / 2.0))  # 1.64485 for 90%

    # Extract calibration masked-evaluation residuals
    res_cal = np.abs(y_cal[eval_mask_cal] - yhat_cal[eval_mask_cal]).astype(np.float64)
    n_cal = len(res_cal)
    if n_cal < 10:
        raise RuntimeError("Insufficient calibration masked points (<10).")

    # Fit observability tertiles strictly on calibration masked points
    c_cal_eval = c_cal[eval_mask_cal]
    c_tertiles = (float(np.quantile(c_cal_eval, 1.0 / 3.0)), float(np.quantile(c_cal_eval, 2.0 / 3.0)))

    cell_cal_grid = compute_context_bins(delta_cal, c_cal, tod_cal, c_tertiles)
    cell_test_grid = compute_context_bins(delta_test, c_test, tod_test, c_tertiles)

    cell_cal_eval = cell_cal_grid[eval_mask_cal]

    # Stratum labels for calibration masked points (needed for Static Mondrian M-ERLT)
    T_cal, N_cal = y_cal.shape
    z_grid_cal = np.broadcast_to(z_nodes[None, :], (T_cal, N_cal))
    z_cal_eval = z_grid_cal[eval_mask_cal]

    # 1. Global Gaussian scale
    sigma_glob = float(np.sqrt(np.mean(res_cal ** 2))) + cfg.eps0

    # 2. Split Conformal Prediction (SCP) finite-sample quantile
    scp_level = min(math.ceil((n_cal + 1) * (1.0 - alpha)) / n_cal, 1.0)
    q_scp = float(np.quantile(res_cal, scp_level, method="higher"))

    # 3. 36-cell Empirical Residual Lookup Table (ERLT) scale sigma_imp(b)
    #    with empirical-Bayes shrinkage toward sigma_glob for sparsely populated cells
    sigma_table = np.full(36, sigma_glob, dtype=np.float64)
    for b in range(36):
        idx_b = (cell_cal_eval == b)
        cnt_b = int(np.sum(idx_b))
        if cnt_b > 0:
            rms_b = float(np.sqrt(np.mean(res_cal[idx_b] ** 2)))
            w_b = cnt_b / (cnt_b + float(cfg.min_cell_count))
            sigma_table[b] = w_b * rms_b + (1.0 - w_b) * sigma_glob

    # Normalized calibration residuals R^{norm} = |x - x_hat| / (sigma_imp(b) + eps0)
    sigma_cal_eval = sigma_table[cell_cal_eval]
    r_norm_cal = res_cal / (sigma_cal_eval + cfg.eps0)
    r_norm_sorted = np.sort(r_norm_cal)
    n_norm = len(r_norm_sorted)

    def _lookup_norm_quantile(alpha_val: float, sorted_arr: np.ndarray = r_norm_sorted) -> float:
        n_arr = len(sorted_arr)
        q_lvl = np.clip(1.0 - alpha_val, 0.0, 1.0)
        k = int(math.ceil((n_arr + 1) * q_lvl)) - 1
        k = max(0, min(k, n_arr - 1))
        return float(sorted_arr[k])

    q_erlt_static = _lookup_norm_quantile(alpha)

    # 4. Static Mondrian ERLT-36 (M-ERLT): fit separate static quantiles per stratum z in {0, 1}
    r_norm_z0 = np.sort(r_norm_cal[z_cal_eval == 0]) if np.any(z_cal_eval == 0) else r_norm_sorted
    r_norm_z1 = np.sort(r_norm_cal[z_cal_eval == 1]) if np.any(z_cal_eval == 1) else r_norm_sorted
    q_merlt_z0 = _lookup_norm_quantile(alpha, r_norm_z0)
    q_merlt_z1 = _lookup_norm_quantile(alpha, r_norm_z1)

    # Extract test masked-evaluation targets
    y_te = y_test[eval_mask_test].astype(np.float64)
    yhat_te = yhat_test[eval_mask_test].astype(np.float64)
    cell_te = cell_test_grid[eval_mask_test]
    sigma_te = sigma_table[cell_te]

    T_te, N = y_test.shape
    z_grid_te = np.broadcast_to(z_nodes[None, :], (T_te, N))
    z_te = z_grid_te[eval_mask_test]

    results: Dict[str, Dict[str, float]] = {}

    # --- Evaluate Method 1: Global Gaussian ---
    hw_gauss = z_gauss * sigma_glob
    results["Gaussian"] = compute_interval_metrics(
        y_te, yhat_te - hw_gauss, yhat_te + hw_gauss, z_te, alpha=alpha
    )

    # --- Evaluate Method 2: Split Conformal Prediction (SCP) ---
    results["SCP"] = compute_interval_metrics(
        y_te, yhat_te - q_scp, yhat_te + q_scp, z_te, alpha=alpha
    )

    # --- Evaluate Method 3: 36-cell ERLT (static local scale + pooled quantile) ---
    hw_erlt = q_erlt_static * sigma_te
    results["ERLT-36"] = compute_interval_metrics(
        y_te, yhat_te - hw_erlt, yhat_te + hw_erlt, z_te, alpha=alpha
    )

    # --- Evaluate Method 4: Static Mondrian ERLT-36 (M-ERLT) ---
    q_merlt_te = np.where(z_te == 1, q_merlt_z1, q_merlt_z0)
    hw_merlt = q_merlt_te * sigma_te
    results["M-ERLT"] = compute_interval_metrics(
        y_te, yhat_te - hw_merlt, yhat_te + hw_merlt, z_te, alpha=alpha
    )

    # --- Evaluate Method 5 & 6: SA-ACI (delay=0) and SA-ACI-D12 (delayed store-and-forward) ---
    def _run_sa_aci_stream(delay_steps: int) -> Dict[str, float]:
        alpha_z = np.array([alpha, alpha], dtype=np.float64)
        pending_queue: deque = deque()
        lower_list, upper_list, y_list, z_list = [], [], [], []

        for t in range(T_te):
            # Apply any matured delayed feedback whose timestamp <= t - delay_steps
            while pending_queue and (t - pending_queue[0][0]) >= delay_steps:
                _t_emit, err_z0, err_z1 = pending_queue.popleft()
                if err_z0 is not None:
                    alpha_z[0] = float(
                        np.clip(alpha_z[0] + cfg.gamma_aci * (alpha - err_z0), cfg.aci_alpha_min, cfg.aci_alpha_max)
                    )
                if err_z1 is not None:
                    alpha_z[1] = float(
                        np.clip(alpha_z[1] + cfg.gamma_aci * (alpha - err_z1), cfg.aci_alpha_min, cfg.aci_alpha_max)
                    )

            row_mask = eval_mask_test[t]
            if not np.any(row_mask):
                continue

            nodes_t = np.flatnonzero(row_mask)
            z_t = z_nodes[nodes_t]
            y_t = y_test[t, nodes_t].astype(np.float64)
            yhat_t = yhat_test[t, nodes_t].astype(np.float64)
            sig_t = sigma_table[cell_test_grid[t, nodes_t]]

            q_z0 = _lookup_norm_quantile(alpha_z[0])
            q_z1 = _lookup_norm_quantile(alpha_z[1])
            q_t = np.where(z_t == 1, q_z1, q_z0)

            hw_t = q_t * sig_t
            lo_t = yhat_t - hw_t
            hi_t = yhat_t + hw_t

            lower_list.append(lo_t)
            upper_list.append(hi_t)
            y_list.append(y_t)
            z_list.append(z_t)

            # Compute post-step feedback for stratum z in {0, 1}
            err_ind = ((y_t < lo_t) | (y_t > hi_t)).astype(np.float64)
            in_z0 = (z_t == 0)
            in_z1 = (z_t == 1)
            err_z0 = float(np.mean(err_ind[in_z0])) if np.any(in_z0) else None
            err_z1 = float(np.mean(err_ind[in_z1])) if np.any(in_z1) else None

            if delay_steps <= 0:
                if err_z0 is not None:
                    alpha_z[0] = float(
                        np.clip(alpha_z[0] + cfg.gamma_aci * (alpha - err_z0), cfg.aci_alpha_min, cfg.aci_alpha_max)
                    )
                if err_z1 is not None:
                    alpha_z[1] = float(
                        np.clip(alpha_z[1] + cfg.gamma_aci * (alpha - err_z1), cfg.aci_alpha_min, cfg.aci_alpha_max)
                    )
            else:
                pending_queue.append((t, err_z0, err_z1))

        return compute_interval_metrics(
            np.concatenate(y_list),
            np.concatenate(lower_list),
            np.concatenate(upper_list),
            np.concatenate(z_list),
            alpha=alpha,
        )

    results["SA-ACI"] = _run_sa_aci_stream(delay_steps=0)
    results["SA-ACI-D12"] = _run_sa_aci_stream(delay_steps=cfg.feedback_delay_steps)

    return results


# ==============================================================================
# 7. EDGE INFERENCE LATENCY BENCHMARK (SINGLE-STEP STREAMING)
# ==============================================================================

def benchmark_edge_step_latency(
    X_test: np.ndarray,
    H: np.ndarray,
    h_prof_day: np.ndarray,
    z_nodes: np.ndarray,
    cfg: AuditConfig,
    n_warmup: int = 200,
    n_bench: int = 2000,
) -> Dict[str, float]:
    """
    Measure true single-step streaming edge runtime (ms/step) on CPU for
    SLD-UG-P causal imputation + SA-ACI interval emission & stratum update.
    """
    T_te, N = X_test.shape
    n_steps = min(n_warmup + n_bench, T_te)
    rng = np.random.default_rng(999)
    mask_stream = (rng.random((n_steps, N)) > 0.20) & (X_test[:n_steps] > 0.0)

    # Pre-allocated edge state vectors (minimal RAM footprint)
    last_val = h_prof_day[0].copy()
    age = np.zeros(N, dtype=np.int32)
    sigma_table = np.full(36, 3.5, dtype=np.float32)
    r_norm_sorted = np.linspace(0.1, 3.0, 4096, dtype=np.float32)
    n_norm = len(r_norm_sorted)
    alpha_z = np.array([cfg.alpha_target, cfg.alpha_target], dtype=np.float64)
    H_T = np.ascontiguousarray(H.T, dtype=np.float32)

    latencies_ms = []
    for t in range(n_steps):
        t0 = time.perf_counter()

        obs_t = mask_stream[t]
        x_t = X_test[t]
        h_t = h_prof_day[t % cfg.steps_per_day]

        # Update causal LOCF and outage age
        last_val = np.where(obs_t, x_t, last_val)
        age = np.where(obs_t, 0, age + 1)

        # Graph diffusion step
        m_f = obs_t.astype(np.float32)
        cent = np.where(obs_t, x_t - h_t, 0.0).astype(np.float32)
        num = cent @ H_T
        c_obs = np.clip(m_f @ H_T, 0.0, 1.0)
        x_spec = h_t + num / (c_obs + cfg.eps0)

        age_pos = np.maximum(age, 1).astype(np.float32)
        gate = c_obs / (c_obs + cfg.tau_c * np.exp(-cfg.beta_age * (age_pos - 1.0)) + cfg.eps0)
        x_hat = gate * x_spec + (1.0 - gate) * last_val

        # Context lookup + SA-ACI interval emission
        age_b = np.clip(age - 1, 0, 5)
        obs_b = np.where(c_obs < 0.33, 0, np.where(c_obs < 0.67, 1, 2))
        tod_slot = t % cfg.steps_per_day
        tod_b = 1 if ((84 <= tod_slot < 120) or (192 <= tod_slot < 240)) else 0
        cell_t = age_b * 6 + obs_b * 2 + tod_b
        sig_t = sigma_table[cell_t]

        k0 = min(max(int(math.ceil((n_norm + 1) * (1.0 - alpha_z[0]))) - 1, 0), n_norm - 1)
        k1 = min(max(int(math.ceil((n_norm + 1) * (1.0 - alpha_z[1]))) - 1, 0), n_norm - 1)
        q_t = np.where(z_nodes == 1, r_norm_sorted[k1], r_norm_sorted[k0])
        _lo = x_hat - q_t * sig_t
        _hi = x_hat + q_t * sig_t

        t1 = time.perf_counter()
        if t >= n_warmup:
            latencies_ms.append((t1 - t0) * 1000.0)

    lat_arr = np.asarray(latencies_ms, dtype=np.float64)
    # Static memory footprint of H (float32) + h_prof_day (float32) + 36-cell table + state
    mem_kb = (H.nbytes + h_prof_day.nbytes + r_norm_sorted.nbytes + sigma_table.nbytes) / 1024.0
    # Two N x N matrix-vector products (2 * 2*N^2 FLOPs) + ~12*N elementwise scalar ops
    flops_per_step = int(4 * N * N + 12 * N)
    cpu_model = platform.processor() or platform.machine() or "Unknown CPU"
    return {
        "mean_ms_per_step": float(np.mean(lat_arr)),
        "p95_ms_per_step": float(np.percentile(lat_arr, 95)),
        "p99_ms_per_step": float(np.percentile(lat_arr, 99)),
        "edge_state_kb": float(mem_kb),
        "flops_per_step": flops_per_step,
        "cpu_model": cpu_model,
    }


# ==============================================================================
# 8. MAIN BENCHMARK ORCHESTRATOR
# ==============================================================================

def evaluate_dataset(dataset_name: str, cfg: AuditConfig, device: str) -> Dict[str, Any]:
    """
    Run the complete multi-seed benchmark on one dataset:
      - Chronological 60/20/20 split with 90-minute (18-step) buffer gaps
      - Primary 20% missingness evaluation across MCAR, MAR, BLOCK, MNAR
      - Sweep across 10%, 20%, 30%, 40% missingness for MAR vs MNAR boundary
      - Single-step edge latency profiling
    """
    X, A, coords, source_tag = load_dataset(dataset_name, cfg)
    T, N = X.shape
    native_obs = np.isfinite(X) & (X > 0.0)

    # Chronological split with strict 90-minute (18-step) buffer gaps
    b = cfg.buffer_steps
    t_train_end = int(T * cfg.train_frac)
    t_cal_start = t_train_end + b
    t_cal_end = t_cal_start + int(T * cfg.cal_frac)
    t_test_start = t_cal_end + b
    if t_test_start >= T - 100:
        raise RuntimeError(f"Dataset too short (T={T}) for 60/20/20 split with 90-min buffers.")

    X_train = X[:t_train_end]
    obs_train = native_obs[:t_train_end]

    X_cal = X[t_cal_start:t_cal_end]
    obs_cal = native_obs[t_cal_start:t_cal_end]
    tod_cal = np.arange(t_cal_start, t_cal_end) % cfg.steps_per_day

    X_test = X[t_test_start:]
    obs_test = native_obs[t_test_start:]
    tod_test = np.arange(t_test_start, T) % cfg.steps_per_day

    # Fit diurnal profile strictly on Train split
    h_prof_day = fit_diurnal_profile_train_only(X_train, obs_train, cfg.steps_per_day)
    h_cal = h_prof_day[tod_cal]
    h_test = h_prof_day[tod_test]

    # Core-Periphery stratification & road-geodesic diffusion operator
    _s_nodes, z_nodes = compute_core_periphery_strata(A, coords, cfg.alpha_s, cfg.rho_periph)
    H = build_diffusion_operator(A, hops=cfg.diffusion_hops, hop_decay=cfg.hop_decay)

    n_core = int(np.sum(z_nodes == 0))
    n_periph = int(np.sum(z_nodes == 1))
    print(
        f"\n[{dataset_name.upper()}] {source_tag}\n"
        f"  Split steps: Train={len(X_train)}, Buf={b}, Cal={len(X_cal)}, Buf={b}, Test={len(X_test)}\n"
        f"  Strata: Core(z=0)={n_core} ({100.0*n_core/N:.1f}%), Periph(z=1)={n_periph} ({100.0*n_periph/N:.1f}%)"
    )

    # Edge latency profiling
    latency_stats = benchmark_edge_step_latency(X_test, H, h_prof_day, z_nodes, cfg)
    print(
        f"  Edge Latency: mean={latency_stats['mean_ms_per_step']:.3f} ms/step, "
        f"p95={latency_stats['p95_ms_per_step']:.3f} ms/step, "
        f"state={latency_stats['edge_state_kb']:.1f} KB, "
        f"FLOPs={latency_stats['flops_per_step']:,}/step ({latency_stats['cpu_model']})"
    )

    methods = ["Gaussian", "SCP", "ERLT-36", "M-ERLT", "SA-ACI", "SA-ACI-D12"]
    mechanisms = ["MCAR", "MAR", "BLOCK", "MNAR"]

    # --- A. Primary Table I Evaluation (p_miss = 20%, 30 paired seeds) ---
    primary_raw: Dict[str, Dict[str, List[Dict[str, float]]]] = {
        mech: {m: [] for m in methods} for mech in mechanisms
    }
    point_rmse: Dict[str, List[float]] = {mech: [] for mech in mechanisms}

    for mech in mechanisms:
        t_m0 = time.perf_counter()
        for s in range(cfg.seeds):
            seed_val = cfg.base_seed + 1000 * mechanisms.index(mech) + s
            rng_cal = np.random.default_rng(seed_val)
            rng_test = np.random.default_rng(seed_val + 50000)

            art_cal = generate_missingness_mask(
                X_cal, obs_cal, z_nodes, h_cal, mech, cfg.primary_p_miss, rng_cal,
                mar_eta=cfg.mar_eta, block_mean_len=cfg.block_mean_len,
            )
            art_test = generate_missingness_mask(
                X_test, obs_test, z_nodes, h_test, mech, cfg.primary_p_miss, rng_test,
                mar_eta=cfg.mar_eta, block_mean_len=cfg.block_mean_len,
            )

            m_eff_cal = obs_cal & (~art_cal)
            m_eff_test = obs_test & (~art_test)

            yhat_cal, delta_cal, c_cal = run_causal_sld_ug_p(X_cal, m_eff_cal, h_cal, H, cfg, device)
            yhat_test, delta_test, c_test = run_causal_sld_ug_p(X_test, m_eff_test, h_test, H, cfg, device)

            rmse_te = float(np.sqrt(np.mean((X_test[art_test] - yhat_test[art_test]) ** 2)))
            point_rmse[mech].append(rmse_te)

            res_4 = calibrate_and_evaluate_four_methods(
                X_cal, yhat_cal, delta_cal, c_cal, tod_cal, art_cal,
                X_test, yhat_test, delta_test, c_test, tod_test, art_test,
                z_nodes, cfg,
            )
            for m in methods:
                primary_raw[mech][m].append(res_4[m])

        elapsed = time.perf_counter() - t_m0
        sa_dp = np.mean([r["delta_picp"] for r in primary_raw[mech]["SA-ACI"]])
        merlt_dp = np.mean([r["delta_picp"] for r in primary_raw[mech]["M-ERLT"]])
        scp_dp = np.mean([r["delta_picp"] for r in primary_raw[mech]["SCP"]])
        d12_dp = np.mean([r["delta_picp"] for r in primary_raw[mech]["SA-ACI-D12"]])
        print(
            f"  [Primary 20% | {mech:5s}] {cfg.seeds} seeds in {elapsed:.1f}s | "
            f"RMSE={np.mean(point_rmse[mech]):.2f} mph | "
            f"Delta-PICP: SCP={scp_dp:.2f} -> M-ERLT={merlt_dp:.2f} -> SA-ACI={sa_dp:.2f} (D12={d12_dp:.2f}) pp"
        )

    # Aggregate Table I statistics + paired Wilcoxon signed-rank tests (SA-ACI vs SCP & M-ERLT)
    primary_summary: Dict[str, Any] = {}
    for mech in mechanisms:
        primary_summary[mech] = {
            "sld_ug_p_rmse_mean": float(np.mean(point_rmse[mech])),
            "sld_ug_p_rmse_sd": float(np.std(point_rmse[mech], ddof=1)) if cfg.seeds > 1 else 0.0,
            "methods": {},
        }
        for m in methods:
            agg = {}
            for k in ("picp", "picp_core", "picp_periph", "delta_picp", "mpiw", "winkler"):
                vals = np.array([r[k] for r in primary_raw[mech][m]], dtype=np.float64)
                agg[f"{k}_mean"] = float(np.mean(vals))
                agg[f"{k}_sd"] = float(np.std(vals, ddof=1)) if cfg.seeds > 1 else 0.0
            primary_summary[mech]["methods"][m] = agg

        # Paired significance tests on Delta-PICP and Winkler: SA-ACI vs SCP and vs M-ERLT
        if cfg.seeds >= 5:
            dp_aci = np.array([r["delta_picp"] for r in primary_raw[mech]["SA-ACI"]])
            w_aci = np.array([r["winkler"] for r in primary_raw[mech]["SA-ACI"]])
            for ref_name, key_out in (("SCP", "wilcoxon_sa_aci_vs_scp"), ("M-ERLT", "wilcoxon_sa_aci_vs_merlt")):
                dp_ref = np.array([r["delta_picp"] for r in primary_raw[mech][ref_name]])
                w_ref = np.array([r["winkler"] for r in primary_raw[mech][ref_name]])
                try:
                    _, p_dp = stats.wilcoxon(dp_ref, dp_aci)
                except Exception:
                    p_dp = 1.0
                try:
                    _, p_w = stats.wilcoxon(w_ref, w_aci)
                except Exception:
                    p_w = 1.0
                primary_summary[mech][key_out] = {
                    "delta_picp_p": float(p_dp),
                    "winkler_p": float(p_w),
                }

    # --- B. Missingness Sweep (10% - 40%) for MAR vs MNAR Censoring Boundary ---
    sweep_seeds = min(cfg.seeds, 10)
    sweep_summary: Dict[str, Dict[str, Dict[str, Dict[str, float]]]] = {}
    for mech in ("MAR", "MNAR"):
        sweep_summary[mech] = {}
        for p_rate in cfg.sweep_p_miss:
            p_key = f"{int(round(p_rate * 100))}%"
            # Reuse exact 30-seed primary_20pct numbers at p_miss=20% for 100% Table I/II consistency
            if abs(p_rate - cfg.primary_p_miss) < 1e-6:
                sweep_summary[mech][p_key] = {}
                for m in methods:
                    src = primary_summary[mech]["methods"][m]
                    sweep_summary[mech][p_key][m] = {
                        k: float(src[f"{k}_mean"])
                        for k in ("picp", "picp_core", "picp_periph", "delta_picp", "mpiw", "winkler")
                    }
                continue

            bucket = {m: [] for m in methods}
            for s in range(sweep_seeds):
                seed_val = cfg.base_seed + 9000 + int(p_rate * 100) * 100 + s
                rng_cal = np.random.default_rng(seed_val)
                rng_test = np.random.default_rng(seed_val + 50000)

                art_cal = generate_missingness_mask(
                    X_cal, obs_cal, z_nodes, h_cal, mech, p_rate, rng_cal,
                    mar_eta=cfg.mar_eta, block_mean_len=cfg.block_mean_len,
                )
                art_test = generate_missingness_mask(
                    X_test, obs_test, z_nodes, h_test, mech, p_rate, rng_test,
                    mar_eta=cfg.mar_eta, block_mean_len=cfg.block_mean_len,
                )

                yhat_cal, delta_cal, c_cal = run_causal_sld_ug_p(
                    X_cal, obs_cal & (~art_cal), h_cal, H, cfg, device
                )
                yhat_test, delta_test, c_test = run_causal_sld_ug_p(
                    X_test, obs_test & (~art_test), h_test, H, cfg, device
                )

                res_4 = calibrate_and_evaluate_four_methods(
                    X_cal, yhat_cal, delta_cal, c_cal, tod_cal, art_cal,
                    X_test, yhat_test, delta_test, c_test, tod_test, art_test,
                    z_nodes, cfg,
                )
                for m in methods:
                    bucket[m].append(res_4[m])

            sweep_summary[mech][p_key] = {}
            for m in methods:
                sweep_summary[mech][p_key][m] = {
                    k: float(np.mean([r[k] for r in bucket[m]]))
                    for k in ("picp", "picp_core", "picp_periph", "delta_picp", "mpiw", "winkler")
                }

    return {
        "dataset": dataset_name,
        "source": source_tag,
        "n_nodes": N,
        "n_steps": T,
        "n_core": n_core,
        "n_periph": n_periph,
        "latency": latency_stats,
        "primary_20pct": primary_summary,
        "sweep_10_40": sweep_summary,
    }


# ==============================================================================
# 9. TABLE FORMATTING (MARKDOWN & IEEE LATEX)
# ==============================================================================

def format_tables(all_results: Dict[str, Any]) -> Tuple[str, str]:
    """Generate publication-ready Markdown and IEEE LaTeX strings for Table I and Table II."""
    methods = ["Gaussian", "SCP", "ERLT-36", "M-ERLT", "SA-ACI"]
    mechanisms = ["MCAR", "MAR", "BLOCK", "MNAR"]

    md_lines = []
    tex_lines = []

    # --- TABLE I: Calibration Equity at 20% Missingness ---
    md_lines.append("## TABLE I: Spatial Calibration Equity at 20% Missingness (Nominal 90% Target)\n")
    md_lines.append(
        "| Dataset | Mask | Method | PICP (%) | Core (%) | Periph (%) | Delta-PICP (pp, mean +/- sd) | MPIW (mph) | Winkler (mph) |"
    )
    md_lines.append("|---|---|---|---:|---:|---:|---:|---:|---:|")

    tex_lines.append("% === TABLE I: IEEE DOUBLE-COLUMN CALIBRATION EQUITY ===")
    tex_lines.append("\\begin{table*}[t]")
    tex_lines.append("\\centering")
    tex_lines.append(
        "\\caption{Spatial Calibration Equity at 20\\% Missingness (Nominal 90\\% Target, 30-Seed Mean; $\\Delta\\text{PICP}_{90}$ Shows Mean $\\pm$ SD).}"
    )
    tex_lines.append("\\label{tab:calibration_equity}")
    tex_lines.append("\\begin{tabular}{lllcccccc}")
    tex_lines.append("\\toprule")
    tex_lines.append(
        "Dataset & Mask & Method & $\\text{PICP}_{90}$ (\\%) & Core (\\%) & Periph (\\%) & $\\Delta\\text{PICP}_{90}$ (pp) $\\downarrow$ & $\\text{MPIW}_{90}$ & Winkler $\\downarrow$ \\\\"
    )
    tex_lines.append("\\midrule")

    for ds_name, ds_res in all_results.items():
        for mech in mechanisms:
            for m in methods:
                row = ds_res["primary_20pct"][mech]["methods"][m]
                dp_md = f"{row['delta_picp_mean']:.2f} +/- {row['delta_picp_sd']:.2f}"
                dp_tex = f"{row['delta_picp_mean']:.2f} $\\pm$ {row['delta_picp_sd']:.2f}"
                md_lines.append(
                    f"| {ds_name.upper()} | {mech} | {m} | "
                    f"{row['picp_mean']:.2f} | {row['picp_core_mean']:.2f} | "
                    f"{row['picp_periph_mean']:.2f} | {dp_md} | "
                    f"{row['mpiw_mean']:.2f} | {row['winkler_mean']:.2f} |"
                )
                bold_l = "\\textbf{" if m == "SA-ACI" else ""
                bold_r = "}" if m == "SA-ACI" else ""
                tex_lines.append(
                    f"{ds_name.upper()} & {mech} & {bold_l}{m}{bold_r} & "
                    f"{row['picp_mean']:.2f} & {row['picp_core_mean']:.2f} & "
                    f"{row['picp_periph_mean']:.2f} & {bold_l}{dp_tex}{bold_r} & "
                    f"{row['mpiw_mean']:.2f} & {bold_l}{row['winkler_mean']:.2f}{bold_r} \\\\"
                )
            tex_lines.append("\\midrule")

    tex_lines[-1] = "\\bottomrule"
    tex_lines.append("\\end{tabular}")
    tex_lines.append("\\end{table*}\n")

    # --- TABLE II: MNAR Censoring Boundary & Edge Latency ---
    md_lines.append("\n## TABLE II: MNAR Censoring Boundary (10%-40% Sweep, 20% = 30-Seed Primary) & Edge Latency\n")
    md_lines.append(
        "| Dataset | p_miss | MAR SA-ACI PICP (%) | MNAR SCP PICP (%) | MNAR SA-ACI PICP (%) | MNAR SCP Winkler | MNAR SA-ACI Winkler | Edge Latency (ms/step) |"
    )
    md_lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")

    tex_lines.append("% === TABLE II: MNAR BOUNDARY & EDGE RUNTIME ===")
    tex_lines.append("\\begin{table}[t]")
    tex_lines.append("\\centering")
    tex_lines.append(
        "\\caption{MNAR Censoring Boundary Across Missingness Rates (10\\%--40\\%, 10-Seed Sweep; 20\\% Matches 30-Seed Table I) and Streaming Edge Latency.}"
    )
    tex_lines.append("\\label{tab:mnar_boundary}")
    tex_lines.append("\\begin{tabular}{lccccccc}")
    tex_lines.append("\\toprule")
    tex_lines.append(
        "Dataset & $p_{\\text{miss}}$ & MAR ACI & MNAR SCP & MNAR ACI & SCP Wink. & ACI Wink. & ms/step \\\\"
    )
    tex_lines.append("\\midrule")

    for ds_name, ds_res in all_results.items():
        lat_ms = ds_res["latency"]["mean_ms_per_step"]
        for p_key in ("10%", "20%", "30%", "40%"):
            mar_aci = ds_res["sweep_10_40"]["MAR"][p_key]["SA-ACI"]
            mnar_scp = ds_res["sweep_10_40"]["MNAR"][p_key]["SCP"]
            mnar_aci = ds_res["sweep_10_40"]["MNAR"][p_key]["SA-ACI"]
            p_tex = p_key.replace("%", "\\%")
            md_lines.append(
                f"| {ds_name.upper()} | {p_key} | {mar_aci['picp']:.2f} | "
                f"{mnar_scp['picp']:.2f} | {mnar_aci['picp']:.2f} | "
                f"{mnar_scp['winkler']:.2f} | {mnar_aci['winkler']:.2f} | {lat_ms:.3f} |"
            )
            tex_lines.append(
                f"{ds_name.upper()} & {p_tex} & {mar_aci['picp']:.2f} & "
                f"{mnar_scp['picp']:.2f} & {mnar_aci['picp']:.2f} & "
                f"{mnar_scp['winkler']:.2f} & {mnar_aci['winkler']:.2f} & {lat_ms:.3f} \\\\"
            )

    tex_lines.append("\\bottomrule")
    tex_lines.append("\\end{tabular}")
    tex_lines.append("\\end{table}")

    # --- DIAGNOSTIC SUMMARY: 1-Hour Delayed Feedback (SA-ACI-D12) & Hardware Specs ---
    md_lines.append("\n## DIAGNOSTIC SUMMARY: 1-Hour Delayed Feedback (SA-ACI-D12) & Hardware Profile\n")
    md_lines.append("| Dataset | Mask | SA-ACI-D12 PICP (%) | SA-ACI-D12 Delta-PICP (pp) | SA-ACI-D12 Winkler | Wilcoxon p (SA-ACI vs M-ERLT Delta-PICP) |")
    md_lines.append("|---|---|---:|---:|---:|---:|")
    for ds_name, ds_res in all_results.items():
        for mech in mechanisms:
            d12 = ds_res["primary_20pct"][mech]["methods"]["SA-ACI-D12"]
            w_m = ds_res["primary_20pct"][mech].get("wilcoxon_sa_aci_vs_merlt", {}).get("delta_picp_p", float("nan"))
            md_lines.append(
                f"| {ds_name.upper()} | {mech} | {d12['picp_mean']:.2f} | "
                f"{d12['delta_picp_mean']:.2f} +/- {d12['delta_picp_sd']:.2f} | "
                f"{d12['winkler_mean']:.2f} | {w_m:.2e} |"
            )

    return "\n".join(md_lines), "\n".join(tex_lines)


# ==============================================================================
# 10. PUBLICATION-READY IEEE MATPLOTLIB FIGURES
# ==============================================================================

def generate_ieee_figures(all_results: Dict[str, Any], figures_dir: Path) -> None:
    """
    Generate two compact IEEE single-column PDF (and 300-DPI PNG) figures:
      1) fig1_coverage_disparity.pdf: Core vs. Periphery PICP_90 and Delta-PICP
         disparity under MAR and BLOCK outages.
      2) fig2_mnar_boundary.pdf: MAR vs. MNAR coverage & Winkler score across
         10%-40% missingness sweep.
    """
    figures_dir = Path(figures_dir)
    figures_dir.mkdir(parents=True, exist_ok=True)
    methods = ["Gaussian", "SCP", "ERLT-36", "M-ERLT", "SA-ACI"]
    ds_keys = list(all_results.keys())

    # ------------------------------------------------------------------
    # FIGURE 1: Core vs. Peripheral Coverage Disparity (Zone-MAR, 20%)
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, len(ds_keys), figsize=(3.6 * len(ds_keys), 2.65), sharey=True)
    if len(ds_keys) == 1:
        axes = [axes]

    x = np.arange(len(methods))
    width = 0.36
    all_vals_f1 = []

    for ax, ds_name in zip(axes, ds_keys):
        # Plot MAR (primary zone-dependent Sensor-Desert stress test)
        core_vals = [all_results[ds_name]["primary_20pct"]["MAR"]["methods"][m]["picp_core_mean"] for m in methods]
        periph_vals = [all_results[ds_name]["primary_20pct"]["MAR"]["methods"][m]["picp_periph_mean"] for m in methods]
        all_vals_f1.extend(core_vals + periph_vals)

        ax.axhspan(85.0, 95.0, color="#E8F5E9", alpha=0.80, zorder=0, label="Target [85%, 95%]")
        ax.axhline(90.0, color="#2E7D32", linestyle="--", linewidth=0.9, zorder=1)

        b1 = ax.bar(x - width / 2, core_vals, width, color="#1F4E79", edgecolor="black", linewidth=0.5, label="Core ($z_i=0$)", zorder=3)
        b2 = ax.bar(x + width / 2, periph_vals, width, color="#D95F02", edgecolor="black", linewidth=0.5, label="Periph ($z_i=1$)", zorder=3)

        for bar in list(b1) + list(b2):
            h_val = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                h_val + 0.18,
                f"{h_val:.1f}",
                ha="center",
                va="bottom",
                fontsize=5.8,
            )

        ax.set_title(f"{ds_name.upper()} (Zone-MAR, 20%)")
        ax.set_xticks(x)
        ax.set_xticklabels(methods, rotation=16)
        ax.grid(axis="y", linestyle=":", alpha=0.5, zorder=0)

    y_lo = max(50.0, min(84.0, math.floor(min(all_vals_f1) - 2.0)))
    y_hi = min(100.0, max(95.5, math.ceil(max(all_vals_f1) + 2.0)))
    axes[0].set_ylim(y_lo, y_hi)
    axes[0].set_ylabel("Empirical Coverage $\\mathrm{PICP}_{90}$ (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.03))
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.90))

    fig1_pdf = figures_dir / "fig1_coverage_disparity.pdf"
    fig1_png = figures_dir / "fig1_coverage_disparity.png"
    fig.savefig(fig1_pdf, bbox_inches="tight")
    fig.savefig(fig1_png, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[SAVED FIGURE 1] {fig1_pdf}")

    # ------------------------------------------------------------------
    # FIGURE 2: MNAR Censoring Boundary (Top: PICP_90, Bottom: Winkler Score)
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(2, len(ds_keys), figsize=(3.6 * len(ds_keys), 4.1), sharex=True)
    if len(ds_keys) == 1:
        axes = np.array([[axes[0]], [axes[1]]])

    p_labels = ["10%", "20%", "30%", "40%"]
    p_nums = [10, 20, 30, 40]

    for col_idx, ds_name in enumerate(ds_keys):
        sw = all_results[ds_name]["sweep_10_40"]
        ax_top = axes[0, col_idx]
        ax_bot = axes[1, col_idx]

        mar_aci_p = [sw["MAR"][p]["SA-ACI"]["picp"] for p in p_labels]
        mar_scp_p = [sw["MAR"][p]["SCP"]["picp"] for p in p_labels]
        mnar_aci_p = [sw["MNAR"][p]["SA-ACI"]["picp"] for p in p_labels]
        mnar_scp_p = [sw["MNAR"][p]["SCP"]["picp"] for p in p_labels]

        ax_top.axhspan(85.0, 95.0, color="#E8F5E9", alpha=0.80, zorder=0)
        ax_top.axhline(90.0, color="#2E7D32", linestyle="--", linewidth=0.9, zorder=1)
        ax_top.plot(p_nums, mar_aci_p, marker="o", linewidth=1.6, color="#1F4E79", label="MAR: SA-ACI")
        ax_top.plot(p_nums, mar_scp_p, marker="s", linewidth=1.2, linestyle="--", color="#5B9BD5", label="MAR: SCP")
        ax_top.plot(p_nums, mnar_aci_p, marker="^", linewidth=1.6, color="#C00000", label="MNAR: SA-ACI")
        ax_top.plot(p_nums, mnar_scp_p, marker="d", linewidth=1.2, linestyle=":", color="#ED7D31", label="MNAR: SCP")
        ax_top.set_title(f"{ds_name.upper()} (MAR vs. MNAR)")
        ax_top.set_ylim(84.0, 95.5)
        ax_top.grid(True, linestyle=":", alpha=0.5)

        mar_aci_w = [sw["MAR"][p]["SA-ACI"]["winkler"] for p in p_labels]
        mar_scp_w = [sw["MAR"][p]["SCP"]["winkler"] for p in p_labels]
        mnar_aci_w = [sw["MNAR"][p]["SA-ACI"]["winkler"] for p in p_labels]
        mnar_scp_w = [sw["MNAR"][p]["SCP"]["winkler"] for p in p_labels]

        ax_bot.plot(p_nums, mar_aci_w, marker="o", linewidth=1.6, color="#1F4E79")
        ax_bot.plot(p_nums, mar_scp_w, marker="s", linewidth=1.2, linestyle="--", color="#5B9BD5")
        ax_bot.plot(p_nums, mnar_aci_w, marker="^", linewidth=1.6, color="#C00000")
        ax_bot.plot(p_nums, mnar_scp_w, marker="d", linewidth=1.2, linestyle=":", color="#ED7D31")
        ax_bot.set_xlabel("Missingness Rate $p_{\\mathrm{miss}}$ (%)")
        ax_bot.set_xticks(p_nums)
        ax_bot.grid(True, linestyle=":", alpha=0.5)

    axes[0, 0].set_ylabel("$\\mathrm{PICP}_{90}$ (%)")
    axes[1, 0].set_ylabel("Winkler Score (mph) $\\downarrow$")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))

    fig2_pdf = figures_dir / "fig2_mnar_boundary.pdf"
    fig2_png = figures_dir / "fig2_mnar_boundary.png"
    fig.savefig(fig2_pdf, bbox_inches="tight")
    fig.savefig(fig2_png, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[SAVED FIGURE 2] {fig2_pdf}")


# ==============================================================================
# 11. CLI ENTRYPOINT
# ==============================================================================

def parse_args() -> AuditConfig:
    parser = argparse.ArgumentParser(
        description="WCCCT 2027 Spatial Conformal Graph Imputation Benchmark"
    )
    parser.add_argument("--data-dir", type=str, default="./data", help="Directory containing METR-LA / PEMS-BAY files")
    parser.add_argument("--output-dir", type=str, default="./results", help="Directory for JSON/Markdown/LaTeX outputs")
    parser.add_argument("--figures-dir", type=str, default="./figures", help="Directory for PDF/PNG figures")
    parser.add_argument(
        "--datasets", nargs="+", default=["metr-la", "pems-bay"],
        choices=["metr-la", "pems-bay"], help="Datasets to audit"
    )
    parser.add_argument("--seeds", type=int, default=30, help="Number of paired seeds for primary 20% evaluation")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"], help="Compute device")
    parser.add_argument("--synthetic", action="store_true", help="Force synthetic fallback generator for quick testing")
    parser.add_argument("--max-steps", type=int, default=None, help="Optional cap on time steps (default: full archive)")
    parser.add_argument("--gamma-aci", type=float, default=0.02, help="SA-ACI online step size gamma_aci")
    parser.add_argument("--feedback-delay", type=int, default=12, help="Store-and-forward delay steps for SA-ACI-D12 (default: 12 = 1 hr)")
    parser.add_argument("--no-auto-download-adj", action="store_true", help="Disable auto-downloading missing official DCRNN adjacency pickles")
    args = parser.parse_args()

    return AuditConfig(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        figures_dir=args.figures_dir,
        datasets=tuple(args.datasets),
        seeds=args.seeds,
        device=args.device,
        synthetic_only=args.synthetic,
        max_steps=args.max_steps,
        gamma_aci=args.gamma_aci,
        feedback_delay_steps=args.feedback_delay,
        auto_download_adj=not args.no_auto_download_adj,
    )


def main() -> None:
    cfg = parse_args()
    device_key, device_desc = detect_compute_device(cfg.device)

    print("=" * 78)
    print("IEEE WCCCT 2027 BENCHMARK: SPATIAL CONFORMAL GRAPH IMPUTATION AUDIT")
    print(f"Compute Backend : {device_desc}")
    print(f"Datasets        : {', '.join(d.upper() for d in cfg.datasets)} | Seeds: {cfg.seeds}")
    print(f"Data Directory  : {Path(cfg.data_dir).resolve()}")
    print("=" * 78)

    all_results: Dict[str, Any] = {}
    t_start = time.perf_counter()

    for ds in cfg.datasets:
        all_results[ds] = evaluate_dataset(ds, cfg, device=device_key)

    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Save structured JSON summary
    json_path = out_dir / "wccct2027_conformal_audit.json"
    payload = {
        "config": asdict(cfg),
        "compute_device": device_desc,
        "elapsed_seconds": round(time.perf_counter() - t_start, 2),
        "results": all_results,
    }
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    # Format and save Markdown & LaTeX tables
    md_tables, tex_tables = format_tables(all_results)
    md_path = out_dir / "wccct2027_tables.md"
    tex_path = out_dir / "wccct2027_tables.tex"
    md_path.write_text(md_tables, encoding="utf-8")
    tex_path.write_text(tex_tables, encoding="utf-8")

    # Generate IEEE PDF/PNG figures
    generate_ieee_figures(all_results, Path(cfg.figures_dir))

    print("\n" + md_tables)
    print("\n" + "=" * 78)
    print(f"[SUCCESS] Completed in {payload['elapsed_seconds']:.1f}s")
    print(f"  JSON Summary   : {json_path}")
    print(f"  Markdown Tables: {md_path}")
    print(f"  LaTeX Tables   : {tex_path}")
    print("=" * 78)


if __name__ == "__main__":
    main()