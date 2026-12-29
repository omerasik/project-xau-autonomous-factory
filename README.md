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
- **Phase 7–10 (4.40B Trials + Nested Walk-Forward + Scale-Invariant Multiplicative CompDD + Clean Cov-EXP3 + Telegram Live Scanner)**:
  - **4.40B+ Cumulative Exact Backtests**: Ingests Colab v6 (`2.49B`) alongside v1–v6 (`4,403,966,741` exact backtests across `79` committed `Exact Decimal` sleeves).
  - **Nested Annual WFO & CompDD Hard-Truth Control (`phase7_wfo_engine.py`, `phase8_wfo_engine.py`)**: Annual causal roster rotation with 5-day purge and scale-invariant multiplicative compounding drawdown brakes (`CompDD <= 10.0%`).
  - **Autonomous Brain Ablation & Phase 10 Clean Cov-EXP3 (`phase9_autonomous_brain.py`, `phase10_engine.py`)**: Cleanly removed counterproductive trailing-60d penalty (`+28.96R/y`, `Sharpe=2.12`, `CompDD=9.63%`, `10/11` hard-truth gates, zero artificial daily loss clipping).
  - **Dynamic `PAPER_ONLY` Live Signal Engine (`xau_factory/paper/`)**: SQLite signal journal, live Yahoo/Binance tail fetcher, and Telegram webhook alerts (with `TG_BOT_TOKEN` fallback).
- **Phase 11 (Hedge-Fund Blueprint: 43-Family Participant-Behavior & Alpha Discovery Engine + Probabilistic 5-Regime Simplex + Champion–Challenger Meta-Backtested Decay Engine)**:
  - **43 Strategy Families (6 New Participant-Behavior & Microstructure Alphas)**: `xau_factory/features/phase11_participant_alphas.py` adds strictly prefix-invariant features (`vpin_toxicity_z`, `kyle_lambda_z`, `forced_liq_pressure`, `algo_crowding_sync`, `gamma_pin_magnet`, `carry_funding_crowding`) and 6 causal families (`forced_liquidation_cascade_reversal`, `dealer_gamma_pin_exhaustion`, `crowded_algo_herding_contrarian`, `flow_toxicity_vpin_absorption`, `session_fix_rebalance_flow`, `funding_carry_squeeze_asymmetry`), wired into `schema.py`, `symbolic.py` (GP terminals), `compiler.py` (`garch_vol_z` + 2 participant confirmation filters), `pinescript.py` (exact causal Pine v5 blocks), and `colab/project_xau_gpu_factory.py` (`build_colab_43_family_signals`).
  - **Probabilistic 5-Regime Simplex (`xau_factory/adaptive/probabilistic_regimes.py`)**: Combines Forward-Only HMM, BOCPD, causal `GARCH(1,1)`, Mahalanobis anomaly detection, and `CausalOnlineRegimeLearner` across `{BULL_TREND, BEAR_TREND, SIDEWAYS_RANGE, HIGH_VOLATILITY, LIQUIDITY_CRISIS}` with smooth crisis capital-preservation throttle.
  - **Alpha Discovery Engine (`xau_factory/discovery/`)**:
    - `alpha_decay_capacity.py`: Strictly causal rolling decay hazard (`0..t-1`), alpha half-life, and Almgren-Chriss square-root market-impact / small-capital capacity model (`$25k..$500M`).
    - `causal_attribution.py`: Cross-fitted Ridge Double-ML causal attribution with Peters-Bühlmann environment invariance + evolutionary symbolic causal formula discovery.
    - `abm_adversarial.py`: 5-agent microstructure ABM (`simulate_participant_abm`) + 4-scenario adversarial game-theory stress test (copycat crowding decay, predatory stop-hunt tails, liquidity cost surge, block-bootstrap p10).
  - **13-Metric / 5-Edge Institutional Scorecard & Champion–Challenger Governance (`institutional_metrics.py`, `phase11_engine.py`)**: Immutable `PAPER_ONLY` / `allow_autonomous_live_code_mutation=False` gatekeeper requiring all validation gates + explicit `human_approval_token`, continuous Champion–Challenger shadow arena with 5-day purge, and switching-mechanism meta-backtest comparing Disciplined Champion–Challenger vs Annual WFO (`Phase 10`) vs Frozen Champions vs Naive Greedy Switcher.
  - **Live Governance & Regime Card**: `build_live_governance_and_regime_card` in `xau_factory/paper/live_signal_engine.py`.
- **Phase 12 (Virgin Real-Data Discovery on 6 Participant Families + Recovery-Aware Engine + Real 2004–2026 Macro + Colab GPU v7)**:
  - **Virgin Real-Data Discovery (`scripts/run_phase12_real_data_discovery_and_validation.py`)**: Swept `547,000` Discovery-only (`<= 2021-12-31 UTC`) trials across real `BTCUSDT` (`15m`), `ETHUSDT` (`15m`), and `XAUUSD` M1 (`7.20M` bars) on the 6 Phase 11 participant-behavior families; logged 100% of trials to `artifacts/research_ledger.sqlite` (`4,404,513,741` cumulative). **12** locked survivors passed `3x3` plateau `>= 0.80`, `1.5x`/`2.0x` cost stress, Exact Decimal parity (`<= 1.99e-13`), and `|corr| < 0.35` vs Phase 8; in one-shot virgin OOS, **7/12** stayed profitable in **both** `2022–2023` and `2024–2026` (e.g. `BTCUSDT_8H_dealer_gamma_pin_e_bf2f0f20`: `+157.53R` Disc / `+87.61R` Val22–23 / `+13.10R` Hold24–26).
  - **Recovery-Aware Champion–Challenger Engine (`xau_factory/adaptive/phase12_engine.py`)**: Solves the cumulative drawdown-lock starvation trap with strictly causal Recovery Unlock (`0.040 < DD <= 0.082`, `trailing_63d_ret > 0.004`, `vol_ratio <= 1.15`), exact iterative water-filling asset-class risk cap (`max_class_weight=0.32`), and `evaluate_fresh_account_windows` (`Fresh $100k` 2024–2026: **`+10.79%`, `5.43x` mean scale** vs cumulative DD-locked **`+3.45%`, `2.05x`**).
  - **Real 2004–2026 Causal Macro (`5,802` rows)**: Re-benchmarked all models with Yahoo daily causal fallback (`DX-Y.NYB`, `^TNX`, `^IRX`, `^VIX`, `^TNX-^IRX`). Flagship `PHASE12_RECOVERY_CC_EXP3` (`target_ann_vol=0.270`, zero loss clipping): `+26.13 R/y`, `CAGR=28.76%`, `Sharpe=1.989`, `CompDD=9.84%`, `WorstDay=-3.63%`, `569` recovery unlock days, `8/9` gates (`1.5x` cost `+554.11%`, `Adv=0.6401 PASS`, `5-Edge=73.1/100`).
- **Phase 13 (GVZ/VRP Virgin Discovery + Live `PAPER_ONLY` Forward Paper Engine + Interactive Turkish Dashboard)**:
  - **GVZ/VRP Virgin Discovery (`scripts/run_phase13_vol_intel_virgin_and_paper.py`)**: Swept `384,000` Discovery-only (`<= 2021-12-31 UTC`) trials across real `BTCUSDT`, `ETHUSDT`, and `XAUUSD` M1 on the 4 `VOL_INTEL_ALPHA_FAMILIES`; logged 100% of trials to `artifacts/research_ledger.sqlite`. **`2/12`** locked survivors stayed positive in **both** virgin `2022–2023` & `2024–2026` OOS (`BTCUSDT_8H_vi_vrp_trend_filte_afc5b73e` and `BTCUSDT_8H_vi_adaptive_vol_hy_57ac761a`: Val `+25.95R`, Hold `+6.80R`; short-TF `30m/1H` squeeze alphas lost in OOS).
  - **Live `PAPER_ONLY` Forward Paper Engine (`xau_factory/paper/forward_paper_engine.py`, `scripts/run_forward_paper_step.py`)**: Hard-locked against live orders (`live=True` raises `RuntimeError`), merges fresh Binance/Yahoo closed tails in memory, tracks open positions with causal ATR trailing stops / BE / signal / time exits, recent closed paper trades, and dual-OOS shadow pilots (`deliverables/paper_forward/forward_paper_state.json`).
  - **Self-Contained Interactive Turkish Dashboard (`scripts/build_interactive_dashboard.py`)**: Generates `deliverables/dashboard/adaptive_alpha_dashboard.html` with persistent Capital/Risk simulator, 23-year equity canvas, all-strategies leaderboard, open/recent forward paper trades, historical Exact Decimal trade ledger, 5-regime simplex + Champion–Challenger Arena, and empirical block-bootstrap Monte Carlo simulator.

## Google Colab FP32 GPU v7 (H100 / A100 / L4 / T4 — 43 Families, Live DSR Guard, 3-Round Class-Balanced, 1B → 10B → 100B+ Scale)
Click the **Open In Colab** badge above to run on H100 / A100 / L4 / T4 GPUs with **zero manual data upload** (100% backwards-compatible with v4/v5/v6 Drive checkpoints):

1. **Cell 1 (Bootstrap & Auto GPU Profile Detection)**: Mounts Google Drive, installs dependencies, clones/pulls `https://github.com/omerasik/project-xau-autonomous-factory.git`, and auto-tunes batch/SL/TP grids via `detect_colab_gpu_profile()`.
2. **Cell 2 (Seamless 11-Asset Auto-Download + Drive Cache)**: Automatically restores from Google Drive or downloads **BOTH** `XAUUSD` **AND** all 10 multi-asset datasets (`data-api.binance.vision` fallback).
3. **Cell 3 (Autonomous Class-Balanced 3-Round 43-Family GPU Loop — Discovery `<= 2021-12-31 UTC` ONLY)**: Uses `INCLUDE_PHASE11_ALPHAS = True` (`build_colab_43_family_signals()`) and `MIN_SHARPE = None` for asset-class-aware thresholds (`0.45` FX/Metals, `0.60` Index/Energy, `0.85` Crypto). Round 1 runs a broad 43-family 2D-plateau sweep, Round 2 refines class-balanced `(symbol, tf)` winners, Round 3 executes `0.05`-step ATR/pct SL + denser TP/BE/Trail micro-refinement, writing **`colab_live_summary.json`** (with live `dsr_lucky_max_sharpe_18y` & `dsr_lucky_max_sharpe_5y` anti-overfit guards) after every chunk and finishing with Exact Decimal + causal audit + `colab_self_learning_journal.md`.
4. **Cell 4 (Live Monitor, Live DSR Guard & Drive Parity Summary)**: Prints `colab_live_summary.json` (version, families, live DSR lucky-max Sharpe thresholds, class-balanced top 10) without downloading `.sqlite`, and displays or re-runs 50-digit CPU `Exact Decimal` reconciliation — keeping `2022–2026` OOS/Holdout strictly untouched.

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

# 3. Run full test suite & Colab FP32 CPU self-test (37 & 43 families)
.venv/bin/pytest -v
.venv/bin/python colab/project_xau_gpu_factory.py --self-test

# 4. Run Phase 11 & Phase 12 Discovery / Validation Pipelines
.venv/bin/python -u scripts/run_phase11_alpha_discovery_validation.py
.venv/bin/python -u scripts/run_phase12_real_data_discovery_and_validation.py
```

## Repository Layout
- `xau_factory/` — Core engines (Exact Decimal, C AVX-512+OMP, Rust, Numba), data ingestion & timezone audits, causal features/regimes (incl. 43 families & 5-regime probabilistic simplex), `discovery/` (alpha decay, Almgren-Chriss capacity, Double-ML causal attribution, symbolic causal evolution, 5-agent ABM & adversarial stress), plateau selector, adaptive routers (`phase3`–`phase12` recovery-aware Champion–Challenger governance), institutional validation suite (13 metrics & 5 structural edges), PineScript v5 exporter, paper runner.
- `native/` — C (`xau_sim.c`) and Rust (`rust_engine/src/lib.rs`) native simulation kernels (compiled binaries ignored by `.gitignore`).
- `colab/` — Google Colab FP32 GPU v7 factory (`project_xau_gpu_factory.py`, v4/v5/v6-compat + `include_phase11_alphas` 43-family live DSR guard) and self-bootstrapping notebook (`PROJECT_XAU_GPU_Colab.ipynb`).
- `scripts/` — End-to-end dataset builders, sweeps, evolution, and validation pipelines (incl. `run_phase11_alpha_discovery_validation.py`, `run_phase12_real_data_discovery_and_validation.py`, `run_autonomous_self_renewal_cycle.py`).
- `tests/` — Causality, engine reconciliation, portfolio, adaptive router, discovery, governance, and scientific validation test suite.
- `deliverables/` — Audit reports, charts, JSON summaries, and exported strategy specifications (incl. `deliverables/phase11/`, `deliverables/phase12/`).

> **Safety & Scientific Notice**: Strictly `PAPER_ONLY`. Never submits live orders. Always audit high-trial GPU discoveries against `Exact Decimal`, `CPCV PBO <= 0.30`, `DSR(true cumulative N)`, and fresh forward paper trading before risking challenge fees or real capital.
