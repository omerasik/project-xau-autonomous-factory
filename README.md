# PROJECT XAU — Autonomous Multi-Asset Strategy Factory & Causal Adaptive Engine

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/omerasik/project-xau-autonomous-factory/blob/main/colab/PROJECT_XAU_GPU_Colab.ipynb)

Institutional quantitative trading research platform combining **Exact Decimal / C AVX-512+OMP / Rust / FP32 CUDA-CuPy** simulation engines, **25 timeframes (`1m..12m` micro-scalp + `15m..1D` swing)**, **11 real multi-asset datasets (`2004–2026`)**, **2D parameter plateau selection**, and **strictly causal self-adapting regime & EXP3 meta-routers**.

## Research Architecture & Phases
- **Phase 1 (XAU/USD v1)**: 23-year HistData + HuggingFace ZombitX64 M1 UTC (`7.20M` bars), empirical US NFP/CPI timezone audit, 19 timeframes, `12,044,701` clean exact backtests (`5,245,656` quarantined from pre-fix `ORDER_LIMIT` phantom-fill bug), Exact Decimal reconciliation (`< 1e-6`), honest `REJECTED_RESEARCH_ONLY` verdict.
- **Phase 2 (Multi-Asset v2)**: Expanded to **11 real assets across 5 classes** (`XAUUSD`, `USDJPY`, `GBPJPY`, `AUDJPY`, `EURUSD`, `USDCAD`, `SPXUSD`, `NSXUSD`, `BCOUSD`, `BTCUSDT`, `ETHUSDT`), `64,410,617` cumulative exact backtests, rolling FTMO/FundedNext challenge simulation (`PBO(long)=0.9286` exposed argmax overfitting).
- **Phase 3 (Self-Evolving Plateau + Causal Adaptive Routers + Scalp `2m..12m` + Colab GPU v3)**:
  - **25 Timeframes**: `1m..12m` micro-scalp + `15m..1D` intraday/swing (`ALL_TIMEFRAMES` / `ALL_25_TIMEFRAMES`).
  - **2D `(SL x Exit)` Plateau Selector**: Rejects isolated needle spikes; enforces `>=75%` positive `3x3` neighborhood stability & multi-era consistency strictly inside Discovery (`<= 2021-12-31 UTC`).
  - **Causal Adaptive Intelligence**: 8-regime composite classifier, Discovery-only regime bleed masking, online shadow expectancy gate, multi-asset Mixture-of-Experts specialist router, and day-by-day `EXP3` multiplicative-weight + realized-vol targeting allocator (zero artificial daily loss clipping).
- **Phase 4 (31-Family Self-Training + Low-PBO Selector + Macro-Regime 30R Routers + Colab GPU v4)**:
  - **31 Strategy Families**: Full compiler + PineScript v5 integration of the 6 new causal alphas (`volatility_squeeze_breakout`, `post_shock_fade`, `multi_horizon_hurst_switch`, `liquidity_sweep_reversal`, `asymmetric_skew_trend`, `vol_adjusted_carry_momentum`) alongside the 25 base families.
  - **Discovery Durability & Iterative LOO-CPCV PBO Pruning**: `xau_factory/search/pbo_optimizer.py` reduced `PBO(long)` from `0.9286 → 0.5857 → 0.1714` strictly inside Discovery (`<= 2021-12-31 UTC`).
  - **Causal Macro-Regime & DD-Throttled Routers**: `xau_factory/adaptive/phase4_engine.py` adds vol-parity DD-throttled MoE, 30R-targeted EXP3 (`target_ann_vol=0.20`), and FRED macro-regime class tilts (`available_ts_ns < day_id`, zero clipping).
- **Phase 5 (37-Family Macro-Crisis & Short-Balanced Alphas + Risk-Budgeted MoE + Unbottlenecked EXP3 + Colab GPU v5)**:
  - **37 Strategy Families**: Added 6 strictly causal macro-crisis & short-balanced alphas (`macro_rate_trend_breakout`, `vix_expansion_crisis_trend`, `short_bias_breakdown_momentum`, `dual_timeframe_macro_pullback`, `volatility_regime_mean_reversion`, `cross_horizon_tsmom_volscale`).
  - **Balanced Low-PBO Selector**: Seeds up to 1 best durable sleeve per asset class (`FX_Major`, `Metals`, `FX_Carry`, `US_Index`, `Energy`, `Crypto`) with Discovery long/short balance scoring before LOO-CPCV pruning (`target_pbo=0.25`).
  - **Risk-Budgeted & Unbottlenecked Causal Routers**: `xau_factory/adaptive/phase5_engine.py` enforces per-class (`1.8%`) and global (`3.6%`) concurrent risk caps + smooth proportional DD throttling (`PHASE5_RISK_BUDGET_MOE_HYBRID`), plus unbottlenecked `max_scale=7.5` fast/slow realized-vol `EXP3` (`sqrt(330)`) with causal FRED crisis tilts.
  - **Google Colab FP32 GPU v5 Package (v4-compatible)**: [`colab/PROJECT_XAU_GPU_Colab.ipynb`](colab/PROJECT_XAU_GPU_Colab.ipynb) + [`colab/project_xau_gpu_factory.py`](colab/project_xau_gpu_factory.py).

- **Phase 6 (Self-Healing Meta-Brain + 1.68B+ Colab GPU Ingestion + Fine Multi-Asset Sweeps + Colab GPU v6)**:
  - **Self-Healing Meta-Brain**: Adaptive causal portfolio supervisor combining regime/macro awareness and self-healing drawdown/expectancy recovery (`xau_factory/adaptive/phase6_meta_brain.py`, optional Cell 4 hook `simulate_causal_self_healing_meta_brain`).
  - **1.68B+ Colab GPU Ingestion & Fine Sweeps**: Ingests `1.68B+` Discovery GPU evaluations from Drive checkpoints alongside targeted fine sweeps across **FX Majors (`EURUSD`, `USDCAD`), Gold (`XAUUSD`), US Indices (`SPXUSD`, `NSXUSD`), and Oil (`BCOUSD`)**.
  - **Google Colab FP32 GPU v6 Package (v4/v5-compatible)**: Asset-class-aware Discovery thresholds (`FX_Major`/`FX_Carry`/`Metals=0.45`, `US_Index`/`Energy=0.60`, `Crypto=0.85`), class-balanced 3-round refinement (Round 3 `0.05`-step ATR/pct SL + denser TP/BE/Trail micro-refinement), and per-chunk `colab_live_summary.json` live monitor via [`colab/PROJECT_XAU_GPU_Colab.ipynb`](colab/PROJECT_XAU_GPU_Colab.ipynb) + [`colab/project_xau_gpu_factory.py`](colab/project_xau_gpu_factory.py).

## Google Colab FP32 GPU v6 (H100 / A100 / L4 / T4 — 37 Families, 3-Round Class-Balanced, 1B → 10B → 100B+ Scale)
Click the **Open In Colab** badge above to run on H100 / A100 / L4 / T4 GPUs with **zero manual data upload** (100% backwards-compatible with v4/v5 Drive checkpoints):

1. **Cell 1 (Bootstrap & Auto GPU Profile Detection)**: Mounts Google Drive, installs dependencies, clones/pulls `https://github.com/omerasik/project-xau-autonomous-factory.git`, and auto-tunes batch/SL/TP grids via `detect_colab_gpu_profile()`.
2. **Cell 2 (Seamless 11-Asset Auto-Download + Drive Cache)**: Automatically restores from Google Drive or downloads **BOTH** `XAUUSD` **AND** all 10 multi-asset datasets (`data-api.binance.vision` fallback).
3. **Cell 3 (Autonomous Class-Balanced 3-Round 37-Family GPU Loop — Discovery `<= 2021-12-31 UTC` ONLY)**: Uses `MIN_SHARPE = None` for asset-class-aware thresholds (`0.45` FX/Metals, `0.60` Index/Energy, `0.85` Crypto). Round 1 runs a broad 37-family 2D-plateau sweep, Round 2 refines class-balanced `(symbol, tf)` winners, Round 3 executes `0.05`-step ATR/pct SL + denser TP/BE/Trail micro-refinement, writing **`colab_live_summary.json`** after every chunk and finishing with Exact Decimal + causal audit + `colab_self_learning_journal.md`.
4. **Cell 4 (Live Monitor, Drive Parity & Optional Phase 6 Meta-Brain Summary)**: Prints `colab_live_summary.json` without downloading `.sqlite`, and displays or re-runs 50-digit CPU `Exact Decimal` reconciliation plus Discovery-only `EXP3` / `Macro-Crisis EXP3` / optional Phase 6 `Self-Healing Meta-Brain` checks — keeping `2022–2026` OOS/Holdout strictly untouched.

### Scientific DSR Lucky-Max-Sharpe Warning (Bailey & López de Prado)
| Cumulative Trials (`N`) | Null Lucky Max Sharpe (18y FX/Gold) | Null Lucky Max Sharpe (5y Discovery Crypto) |
|---:|---:|---:|
| `1,000,000` (1M) | `1.123` | `2.131` |
| `1,000,000,000` (1B) | `1.416` | `2.686` |
| `10,000,000,000` (10B) | `1.501` | `2.848` |
| `100,000,000,000` (100B) | `1.582` | `3.002` |

## Quick Start (Local)
```bash
# 1. Install environment
python3 -m venv .venv && .venv/bin/pip install -e ".[dev]"

# 2. Rebuild sealed market datasets locally (large Parquets are gitignored)
.venv/bin/python -u scripts/build_sealed_dataset.py
.venv/bin/python -u scripts/build_multi_asset_datasets.py --group all

# 3. Run full test suite & Colab FP32 CPU self-test
.venv/bin/pytest -v
.venv/bin/python colab/project_xau_gpu_factory.py --self-test
```

## Repository Layout
- `xau_factory/` — Core engines (Exact Decimal, C AVX-512+OMP, Rust, Numba), data ingestion & timezone audits, causal features/regimes, plateau selector, adaptive routers, validation suite, PineScript v5 exporter, paper runner.
- `native/` — C (`xau_sim.c`) and Rust (`rust_engine/src/lib.rs`) native simulation kernels (compiled binaries ignored by `.gitignore`).
- `colab/` — Google Colab FP32 GPU v6 factory (`project_xau_gpu_factory.py`, v4/v5-compat) and self-bootstrapping notebook (`PROJECT_XAU_GPU_Colab.ipynb`).
- `scripts/` — End-to-end dataset builders, sweeps, evolution, and validation pipelines.
- `tests/` — Causality, engine reconciliation, portfolio, adaptive router, and scientific validation test suite.
- `deliverables/` — Audit reports, charts, JSON summaries, and exported strategy specifications.

> **Safety & Scientific Notice**: Strictly `PAPER_ONLY`. Never submits live orders. Always audit high-trial GPU discoveries against `Exact Decimal`, `CPCV PBO <= 0.30`, `DSR(true cumulative N)`, and fresh forward paper trading before risking challenge fees or real capital.
