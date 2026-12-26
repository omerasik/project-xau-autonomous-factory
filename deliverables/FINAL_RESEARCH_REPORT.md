# PROJECT XAU — Autonomous Strategy Factory Final Report

**Overall Verdict**: `0 / 16` candidates passed ALL scientific & target gates (`>= 30R/yr`, `Sharpe >= 2.0`, `DSR >= 0.95`, `PBO <= 0.30`, `BH FDR <= 0.05`, cost stress `1.5x > 0`, positive `2022–2023` Validation, positive untouched `2024–2026` Holdout, plateau stability, dual-engine reconciliation).

## 1. Real Historical Dataset & Timezone Audit
- **Dataset**: `xauusd-m1-utc-sealed-v1` (`7,198,074` M1 bars, `23` calendar years)
- **Coverage**: `2004-06-11 04:18:00+00:00` → `2026-11-13 21:58:00+00:00`
- **SHA-256**: `b861b80eaf1665e3e9e05abf1909ffe0b336aada780542a242562ecb6fe72dcd`
- **HF Pre-2009 Spliced**: `True` (volume coverage: `90.1%`)
- **HistData US Macro Spike Audit**: Jan winter peak `13:30` (expected `13:30 UTC`), Jul summer peak `12:30` (expected `12:30 UTC`)
- **HF Timezone Rule Detected**: `EET_EEST` | Overlap median diff: `0.005066%` | Return corr: `0.79607`

## 2. Compute Engine Benchmark (Real XAU/USD)
| Timeframe | Bars | Python Decimal (bt/s) | Numba Parallel (bt/s) | C AVX-512+OMP (bt/s) | Rust Threads (bt/s) | Fastest |
|---|---:|---:|---:|---:|---:|---|
| 1H | 132,093 | 0.91 | 4,931.3 | 4,951.8 | 3,344.4 | `c_avx512_omp` |
| 15m | 521,009 | 0.26 | 1,058.7 | 1,179.6 | 718.7 | `c_avx512_omp` |

## 3. Search Scale & Screening Recall Audit (Fixing the 85.9% Miss Rate)
- **Discrete Combinatorial Genome Space**: `3760177043456631402135552000` unique combinations
- **Exact Trade Backtests Executed (cumulative)**: `12,044,701`
- **Legacy Proxy Miss Rate**: `85.9%` → **New Exact Compiled Miss Rate**: `0.0000%` (Top-5% Recall `100.00%`, Positive-Edge Miss Rate `0.0000%`, Pearson corr `1.0`, max |R diff| `0.0`)
- **Pool CPCV/PBO (Discovery)**: `PBO = 0.5714` (`70` splits, mean IS Sharpe `0.9942`, mean OOS Sharpe `0.6008`)

## 4. Adaptive Market Intelligence Comparison (Discovery Only)
- Best Single Specialist: `+295.51R`
- `composite_moe_disc`: Net `+208.57R` | MaxDD `23.10R` | Trades `296` | Skipped(Cash) `0`
- `forward_hmm_moe_disc`: Net `+82.80R` | MaxDD `19.93R` | Trades `281` | Skipped(Cash) `0`
- `bocpd_moe_disc`: Net `+117.68R` | MaxDD `21.81R` | Trades `288` | Skipped(Cash) `0`
- `discounted_bandit_disc`: Net `+239.55R` | MaxDD `23.70R` | Trades `561` | Skipped(Cash) `0`

## 5. Finalists Leaderboard (Exact Decimal Reference Engine)
| Genome | TF | Family | Mean R/yr | Total R | Yrs≥30R | Sharpe | MaxDD(R) | WFA(OOS) | Val 22-23 | Hold 24-26 | DSR(Disc) | BH q | Reconciled | Status |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| `79ac1335fb0c6e06` | 1H | path_sig_momentum | +18.01 | +414.3 | 6/23 | +0.58 | 79.8 | +147.8R (Sh +0.51) | +8.7R | +41.9R | 0.006 | 0.038 | YES | `REJECTED_RESEARCH_ONLY` |
| `044eb0cf7a44fa37` | 4H | ichimoku_trend | +12.67 | +291.3 | 5/23 | +0.61 | 47.4 | +188.4R (Sh +0.71) | -24.2R | +23.2R | 0.098 | 0.018 | YES | `REJECTED_RESEARCH_ONLY` |
| `377b6473d78a4316` | 3H | macd_mom | +12.12 | +278.7 | 5/23 | +0.51 | 37.5 | +104.7R (Sh +0.39) | +37.2R | +3.6R | 0.004 | 0.064 | YES | `REJECTED_RESEARCH_ONLY` |
| `56fed0adf0f7a4d7` | 1H | ichimoku_trend | +10.30 | +237.0 | 3/23 | +0.56 | 38.7 | +78.0R (Sh +0.41) | +6.0R | +18.7R | 0.011 | 0.018 | YES | `REJECTED_RESEARCH_ONLY` |
| `389317e6d81bff59` | 45m | donchian_breakout | +9.89 | +227.5 | 3/23 | +0.41 | 68.6 | +37.7R (Sh +0.15) | +25.9R | +19.7R | 0.002 | 0.049 | YES | `REJECTED_RESEARCH_ONLY` |
| `665fff8b16dc2778` | 6H | path_sig_momentum | +8.94 | +205.7 | 1/23 | +0.56 | 22.6 | -7.6R (Sh -0.04) | +15.3R | +50.6R | 0.003 | 0.045 | YES | `REJECTED_RESEARCH_ONLY` |
| `440b7ba99a09a342` | 3H | pivot_bounce | +8.81 | +202.7 | 3/23 | +0.43 | 44.8 | +9.2R (Sh +0.05) | +2.6R | -12.7R | 0.003 | 0.018 | YES | `REJECTED_RESEARCH_ONLY` |
| `48ab0bbfc27fffb2` | 1H | kalman_trend | +8.43 | +193.8 | 3/23 | +0.49 | 56.7 | +67.2R (Sh +0.41) | -31.7R | +22.6R | 0.007 | 0.018 | YES | `REJECTED_RESEARCH_ONLY` |
| `81e4d7e1f3d78bda` | 3H | kalman_trend | +6.72 | +154.5 | 0/23 | +0.50 | 24.7 | +29.7R (Sh +0.21) | -1.9R | +15.6R | 0.004 | 0.028 | YES | `REJECTED_RESEARCH_ONLY` |
| `2dd2a5ffe09d7c50` | 2H | donchian_40 | +6.49 | +149.2 | 0/23 | +0.60 | 24.9 | +50.9R (Sh +0.32) | -13.0R | +33.2R | 0.013 | 0.018 | YES | `REJECTED_RESEARCH_ONLY` |
| `94f08c7f27e31af0` | 4H | macd_mom | +6.40 | +147.1 | 1/23 | +0.50 | 38.6 | +53.2R (Sh +0.42) | +8.4R | -33.3R | 0.020 | 0.018 | YES | `REJECTED_RESEARCH_ONLY` |
| `69c829e259787a57` | 1D | ichimoku_trend | +6.32 | +145.2 | 3/23 | +0.41 | 13.4 | +74.8R (Sh +0.23) | +9.6R | -5.5R | 0.001 | 0.383 | YES | `REJECTED_RESEARCH_ONLY` |
| `229f5421816a701a` | 4H | kalman_trend | +6.26 | +144.1 | 1/23 | +0.48 | 11.1 | +60.6R (Sh +0.52) | +16.1R | -2.8R | 0.001 | 0.048 | YES | `REJECTED_RESEARCH_ONLY` |
| `2a2227debbe54288` | 3H | ichimoku_trend | +6.21 | +142.7 | 1/23 | +0.58 | 24.9 | +54.9R (Sh +0.39) | -13.2R | -7.6R | 0.024 | 0.048 | YES | `REJECTED_RESEARCH_ONLY` |
| `4153715f1bb80eb3` | 4H | psar_trend | +5.16 | +118.7 | 0/23 | +0.54 | 31.1 | +94.8R (Sh +0.63) | -4.1R | -8.3R | 0.049 | 0.016 | YES | `REJECTED_RESEARCH_ONLY` |
| `8e51dc9c6682acda` | 6H | psar_trend | +4.58 | +105.3 | 0/23 | +0.43 | 37.6 | +76.3R (Sh +0.48) | -25.5R | +5.7R | 0.010 | 0.018 | YES | `REJECTED_RESEARCH_ONLY` |

## 6. Top Candidate Annual R Table (`79ac1335fb0c6e06`)
| Year | Net R | Fixed Ret % | Comp Ret % | Sharpe (ddof=1) | PF | MaxDD (R) | WR % | Trades | Max Loss Streak | ≥30R |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 2004 | -18.68 | -18.68% | -17.41% | -1.91 | 0.54 | 19.60 | 25.0% | 56 | 14 | NO |
| 2005 | +16.36 | +16.36% | +15.68% | +0.80 | 1.25 | 8.00 | 34.3% | 99 | 8 | NO |
| 2006 | +14.22 | +15.55% | +13.50% | +0.55 | 1.18 | 19.54 | 23.8% | 101 | 13 | NO |
| 2007 | +51.90 | +50.57% | +60.61% | +1.74 | 1.78 | 9.08 | 36.3% | 102 | 7 | YES |
| 2008 | +40.32 | +40.32% | +41.88% | +0.86 | 1.52 | 15.64 | 23.3% | 103 | 11 | YES |
| 2009 | +25.01 | +25.01% | +23.47% | +0.88 | 1.31 | 19.23 | 25.0% | 108 | 18 | NO |
| 2010 | +3.27 | +5.86% | +3.25% | +0.23 | 1.04 | 15.55 | 21.1% | 104 | 12 | NO |
| 2011 | +22.52 | +19.93% | +16.14% | +0.62 | 1.26 | 19.28 | 21.3% | 108 | 11 | NO |
| 2012 | +0.19 | +0.19% | -2.57% | +0.01 | 1.00 | 18.30 | 18.8% | 96 | 9 | NO |
| 2013 | +89.25 | +89.26% | +112.50% | +1.54 | 2.12 | 17.05 | 24.0% | 104 | 17 | YES |
| 2014 | +25.92 | +25.92% | +23.97% | +0.81 | 1.30 | 13.23 | 23.0% | 113 | 12 | NO |
| 2015 | +47.12 | +50.45% | +59.35% | +1.70 | 1.68 | 19.66 | 28.6% | 98 | 10 | YES |
| 2016 | +38.96 | +35.62% | +37.61% | +1.17 | 1.55 | 10.08 | 26.5% | 98 | 10 | YES |
| 2017 | +20.39 | +25.01% | +25.85% | +1.07 | 1.38 | 10.51 | 31.6% | 76 | 12 | NO |
| 2018 | -38.07 | -42.69% | -35.55% | -2.09 | 0.57 | 48.16 | 16.7% | 108 | 19 | NO |
| 2019 | -23.09 | -23.09% | -22.32% | -1.08 | 0.74 | 42.59 | 18.9% | 111 | 20 | NO |
| 2020 | +28.68 | +28.68% | +26.32% | +0.78 | 1.34 | 16.16 | 17.3% | 104 | 11 | NO |
| 2021 | +20.60 | +23.66% | +20.55% | +0.66 | 1.23 | 18.65 | 18.9% | 111 | 14 | NO |
| 2022 | -19.30 | -19.40% | -20.16% | -0.68 | 0.79 | 20.61 | 14.7% | 109 | 20 | NO |
| 2023 | +26.85 | +23.89% | +23.03% | +0.90 | 1.39 | 14.95 | 23.0% | 87 | 13 | NO |
| 2024 | -5.73 | -5.73% | -8.53% | -0.17 | 0.94 | 20.99 | 17.8% | 118 | 13 | NO |
| 2025 | -12.59 | -12.59% | -14.14% | -0.42 | 0.86 | 28.96 | 18.1% | 105 | 23 | NO |
| 2026 | +60.18 | +60.18% | +68.83% | +1.51 | 1.89 | 14.22 | 21.0% | 81 | 12 | YES |

## 7. Paper Trader Smoke Test (`PAPER_ONLY`)
- Mode: `PAPER_ONLY` | Genome: `79ac1335fb0c6e06` | Replay trades: `6` | Net R: `25.6421` | Final Equity: `$124,239.36`

## 8. Execution Integrity Audit — Chronological M1 Limit/Stop Fix
- Initial micro-sweeps on `12H`, `8H`, `6H`, and `3H` produced implausible `lim_0.5_2.5R` winners (e.g., `12H` `kalman_innov_rev` `+2,542.28R` / `+141.24R/yr`, `DD 27.91R`).
- M1 forensic audit proved `1,451 / 1,627` (`89.2%`) of same-bar `ORDER_LIMIT` wins hit Take Profit strictly **before** the limit order filled inside the candle (identical signal as `ORDER_MARKET` scored `-1,519.7R`).
- After patching all 3 engines (`exact_engine.py`, `xau_sim.c` `simulate_core` + `simulate_compact_core`, and Rust `lib.rs`) to resolve the exact M1 fill minute `fill_m` and check SL/TP/PTP/`best_fav` strictly chronologically post-fill (SL-only conservative on `fill_m`), that exact same `12H` config collapsed from `+2,542.28R` to **`-562.06R` (`-31.23R/yr`, `DD 564.56R`, `2,779` trades, Decimal vs C diff `6.82e-13`)** — a `3,104.34R` phantom swing eradicated.
- Contaminated `12H/8H/6H/3H` rows were quarantined (`project_xau_v1_invalidated_limit_bug`) and re-run cleanly.

## 9. Google Colab Billion-Scale GPU Expansion
- Ready-to-run CUDA/CuPy 19-TF turnkey package saved at `colab/project_xau_gpu_factory.py` and `colab/PROJECT_XAU_GPU_Colab.ipynb`.

## 9. Self-Improving Brain & Current Market Regime Profile
- Full hypothesis & round-by-round log: `deliverables/RESEARCH_JOURNAL.md`
- MAP-Elites cells filled: `41` across timeframes `['1D', '1H', '2H', '3H', '45m', '4H', '6H']`
- 4H Volatility: Discovery mean ATR `0.5694%` vs Current 2024–2026 Holdout `0.6912%`
