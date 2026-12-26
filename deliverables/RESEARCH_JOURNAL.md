# PROJECT XAU — Self-Improving Research Journal (Discovery Only: 2004–2021)

Generated: `2026-12-25T20:25:42.528229+00:00` | Strict zero-leakage: Validation `2022–2023` & Holdout `2024–2026` untouched.

## All-19-Timeframe Baseline Leaderboard (Phase A)
| Timeframe | Top Family | Mean R/yr | Total R | MaxDD(R) | Trades | Score |
|---|---|---:|---:|---:|---:|---:|
| `4H` | `ichimoku_trend` | +15.85 | +285.3 | 13.1 | 395 | 7.904 |
| `3H` | `ichimoku_trend` | +9.09 | +163.5 | 12.9 | 215 | 4.468 |
| `1H` | `kalman_trend` | +11.27 | +202.8 | 27.1 | 467 | 4.297 |
| `6H` | `psar_trend` | +6.94 | +124.9 | 11.1 | 417 | 4.018 |
| `1D` | `ichimoku_trend` | +7.84 | +141.1 | 11.7 | 75 | 3.772 |
| `2H` | `donchian_40` | +7.22 | +130.1 | 15.4 | 846 | 3.676 |
| `45m` | `donchian_breakout` | +10.81 | +194.5 | 28.5 | 552 | 3.668 |
| `8H` | `kalman_trend` | +8.41 | +151.4 | 20.0 | 148 | 3.607 |
| `15m` | `rsi_divergence` | +12.94 | +232.9 | 48.9 | 759 | 3.452 |
| `25m` | `entropy_breakout` | +7.96 | +143.3 | 20.2 | 377 | 3.428 |
| `30m` | `wavelet_momentum` | +10.13 | +182.3 | 32.8 | 433 | 3.399 |
| `20m` | `wavelet_momentum` | +8.51 | +153.2 | 25.2 | 273 | 3.366 |
| `12H` | `ichimoku_trend` | +5.36 | +96.5 | 10.5 | 169 | 3.285 |
| `5m` | `stat_arb_dxy` | +9.54 | +171.8 | 40.1 | 881 | 2.689 |

## Round 1 — Era × Causal Regime Diagnosis
- Best Baseline Candidate: `ichimoku_trend (4H)` → `+15.85 R/yr`, Sharpe `+0.86`, MaxDD `13.1R`
- **Diagnosed Strong Regimes (mean R > +0.05)**: `['RANGE', 'TREND', 'MEAN_REVERSION', 'HIGH_VOL', 'LOW_VOL', 'BREAKOUT']`
- **Diagnosed Weak / Bleed Regimes (mean R < 0)**: `['LIQUIDITY_SHOCK', 'REGIME_TRANSITION']`
- **Diagnosed Weak Eras**: `[]`

### Discovery Era Summary (Top 20 Seeds Aggregated)
| Era | Trades | Agg Net R | Mean R/Trade | Top Family |
|---|---:|---:|---:|---|
| `2004-2011_bull` | 2536 | +1711.7 | +0.6749 | `ichimoku_trend` |
| `2012-2015_bear` | 1562 | +1058.0 | +0.6773 | `ichimoku_trend` |
| `2016-2018_range` | 1146 | +636.4 | +0.5553 | `ichimoku_trend` |
| `2019-2021_covid_qe` | 1114 | +613.2 | +0.5504 | `ichimoku_trend` |

### Causal Regime Summary
| Regime | Trades | Agg Net R | Mean R/Trade | Top Family |
|---|---:|---:|---:|---|
| `RANGE` | 1168 | +1035.5 | +0.8866 | `ichimoku_trend` |
| `TREND` | 849 | +282.6 | +0.3329 | `ichimoku_trend` |
| `MEAN_REVERSION` | 635 | +107.3 | +0.1689 | `ichimoku_trend` |
| `HIGH_VOL` | 685 | +932.2 | +1.3609 | `ichimoku_trend` |
| `LOW_VOL` | 1519 | +1737.7 | +1.1440 | `ichimoku_trend` |
| `LIQUIDITY_SHOCK` | 663 | -18.0 | -0.0272 | `psar_trend` |
| `BREAKOUT` | 24 | +32.6 | +1.3577 | `psar_trend` |
| `REGIME_TRANSITION` | 815 | -90.7 | -0.1113 | `psar_trend` |

## Round 2 — Targeted Regime/Direction/Order-Type Hypothesis Testing
- Tested `141` hypothesis mutations derived from Round 1 diagnosis.
- Best after Round 2: `ichimoku_trend (4H)` → `+16.52 R/yr`, Sharpe `+0.92`, MaxDD `12.0R` (score `8.839`)
- Average score delta per hypothesis: `non_shock_gate: +0.517`, `bocpd_confirm: -0.326`, `dxy_confirm: -0.574`, `be_1_0: -1.281`, `stop_break_020: -1.528`, `ptp_1_2: -3.154`, `short_only: -3.171`, `htf1d_confirm: -3.695`

## Round 3 — Symbolic GP Formula Synthesis & NSGA-II Hybridization
- Generated & evaluated `438` evolved hybrid/symbolic candidates.
- Best after Round 3: `ichimoku_trend (4H)` → `+16.42 R/yr`, Sharpe `+0.92`, MaxDD `11.0R`
  - Top Symbolic Formula (`4H`): `(perm_ent + skew)` → `+1.31 R/yr`, Sh `+0.27`
  - Top Symbolic Formula (`1D`): `(bb_pctb_c + (levy_area - ret5_z))` → `+1.20 R/yr`, Sh `+0.20`
  - Top Symbolic Formula (`4H`): `(bb_pctb_c + (levy_area - ret5_z))` → `+1.34 R/yr`, Sh `+0.19`

## Round 4 — Plateau-Aware Micro-Parameter Refinement (DE + PSO)
- Refined top `8` distinct architectures using median `(0.90x, 1.00x, 1.10x SL)` plateau objective (eliminating isolated fragile spikes).
- Best after Round 4: `ichimoku_trend (4H)` → `+16.42 R/yr`, Sharpe `+0.92`, MaxDD `11.0R`

## Round 5 — Adaptive Multi-Strategy Meta-Portfolio (Strict Causal Allocators + NO-TRADE Gate)
- Best Single Specialist (Discovery): `+295.51 R`
- `Composite 8-Regime MoE`: Net `+124.08 R`, MaxDD `15.19 R`, Trades `256`, Skipped(Cash) `0`
- `Forward-Only 3-State HMM MoE`: Net `+74.15 R`, MaxDD `15.25 R`, Trades `208`, Skipped(Cash) `0`
- `BOCPD MoE`: Net `+89.88 R`, MaxDD `17.67 R`, Trades `211`, Skipped(Cash) `0`
- `Discounted UCB Bandit`: Net `+212.16 R`, MaxDD `20.20 R`, Trades `574`, Skipped(Cash) `0`

Total Brain exact evaluations: `1,559` in `57.5s` | MAP-Elites filled cells: `41`
