# Phase 12 — Real-Data Virgin Discovery & Recovery-Aware Engine Report

- **Mode**: `PAPER_ONLY` (autonomous live code mutation permanently `False`)
- **Real Causal Macro**: `data/sealed/fred_macro_causal.parquet` (`5,802` rows, `2004-01-03 .. 2026-12-30`)
- **Cumulative Logged Trials (`N_trials`)**: `4,404,513,741`

## Part A — Virgin Real-Data Discovery (6 Phase 11 Participant-Behavior Families)

- Symbols swept: `['BTCUSDT', 'ETHUSDT', 'XAUUSD']` | Timeframes: `['30m', '1H', '2H', '4H', '6H', '8H', '12H', '1D']`
- Stage counts: `{"total_evals": 547000, "plateau_candidates": 87, "cost_15x_20x_passed": 86, "exact_parity_passed": 86, "dml_and_corr_passed": 86, "exported_survivors": 12}`

| Sleeve ID | Symbol | TF | Family | Disc R (tr) | Virgin Val 22–23 R (tr) | Virgin Hold 24–26 R (tr) | Max Corr vs P8 | Parity Diff |
| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `ETHUSDT_8H_flow_toxicity_vpin_a46126d5` | `ETHUSDT` | `8H` | `flow_toxicity_vpin_absorption` | +61.27 (53) | -10.13 (9) | +12.38 (31) | 0.178 | `0.00e+00` |
| `ETHUSDT_12H_dealer_gamma_pin_e_0b8bf3b7` | `ETHUSDT` | `12H` | `dealer_gamma_pin_exhaustion` | +25.45 (161) | +4.81 (86) | +11.60 (127) | 0.108 | `7.11e-15` |
| `BTCUSDT_6H_flow_toxicity_vpin_443fbeca` | `BTCUSDT` | `6H` | `flow_toxicity_vpin_absorption` | +64.17 (316) | +17.21 (160) | +12.95 (245) | 0.264 | `4.26e-14` |
| `BTCUSDT_2H_dealer_gamma_pin_e_987af0c5` | `BTCUSDT` | `2H` | `dealer_gamma_pin_exhaustion` | +131.15 (743) | +17.31 (432) | -39.07 (651) | 0.293 | `5.68e-14` |
| `ETHUSDT_2H_flow_toxicity_vpin_a2ff0d1f` | `ETHUSDT` | `2H` | `flow_toxicity_vpin_absorption` | +166.71 (503) | -28.02 (245) | -14.07 (362) | 0.097 | `5.68e-14` |
| `BTCUSDT_8H_dealer_gamma_pin_e_bf2f0f20` | `BTCUSDT` | `8H` | `dealer_gamma_pin_exhaustion` | +157.53 (294) | +87.61 (147) | +13.10 (239) | 0.316 | `2.84e-14` |
| `BTCUSDT_4H_flow_toxicity_vpin_fcef5464` | `BTCUSDT` | `4H` | `flow_toxicity_vpin_absorption` | +94.93 (209) | +9.10 (98) | +5.59 (159) | 0.279 | `2.84e-14` |
| `ETHUSDT_30m_flow_toxicity_vpin_cd54222d` | `ETHUSDT` | `30m` | `flow_toxicity_vpin_absorption` | +167.45 (721) | -38.31 (331) | +39.91 (567) | 0.129 | `1.99e-13` |
| `BTCUSDT_8H_flow_toxicity_vpin_f66b207d` | `BTCUSDT` | `8H` | `flow_toxicity_vpin_absorption` | +43.28 (97) | +17.54 (49) | +7.37 (69) | 0.225 | `7.11e-15` |
| `ETHUSDT_6H_flow_toxicity_vpin_fc65beaa` | `ETHUSDT` | `6H` | `flow_toxicity_vpin_absorption` | +82.69 (119) | +15.42 (66) | +7.76 (116) | 0.284 | `0.00e+00` |
| `ETHUSDT_12H_session_fix_rebala_3e59cbff` | `ETHUSDT` | `12H` | `session_fix_rebalance_flow` | +67.74 (190) | -27.15 (89) | -67.98 (160) | 0.128 | `2.84e-14` |
| `ETHUSDT_8H_dealer_gamma_pin_e_41ad323d` | `ETHUSDT` | `8H` | `dealer_gamma_pin_exhaustion` | +38.14 (179) | +9.22 (95) | +8.15 (145) | 0.208 | `2.13e-14` |

## Part B — 23-Year Real-Macro Multi-Asset Benchmark

| Strategy | R/yr | CAGR % | Sharpe | Sortino | CompDD % | Worst Day % | Swaps | Unlock Days |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `PHASE12_RECOVERY_CC_EXP3` | +26.13 | 28.76 | 1.989 | 0.000 | 9.84 | -3.63 | 15 | 569 |
| `PHASE11_CHAMPION_CHALLENGER_EXP3` | +25.88 | 28.49 | 2.015 | 0.000 | 8.92 | -3.74 | 15 | 0 |
| `PHASE10_WFO_COV_EXP3` | +25.12 | 27.64 | 2.097 | 0.000 | 9.00 | -3.74 | 0 | 0 |
| `PHASE11_FROZEN_CHAMPIONS_CONTROL` | +25.11 | 27.65 | 2.108 | 0.000 | 12.43 | -3.74 | 0 | 0 |
| `PHASE11_NAIVE_GREEDY_SWITCHER` | +11.62 | 11.76 | 1.149 | 0.000 | 14.74 | -3.59 | 0 | 0 |
| `PHASE12_PLUS_VIRGIN_PARTICIPANT` | +25.99 | 28.58 | 1.978 | 0.000 | 9.84 | -3.63 | 16 | 646 |

## Fresh $100k Account Audit vs Cumulative DD-Carried Path

| Window Start | Mode | Return % | Ann % | Sharpe | CompDD % | Worst Day % | Mean Scale | Static P1+P2 % | Trailing P1+P2 % |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `2022-01-01` | Fresh $100k | +13.64 | +2.74 | 0.506 | 9.02 | -2.18 | 2.80x | 3.9% | 3.9% |
| `2022-01-01` | Cumulative DD | +13.64 | +2.74 | 0.506 | 9.02 | -2.18 | 2.80x | 3.9% | 3.9% |
| `2024-01-01` | Fresh $100k | +10.79 | +3.61 | 0.516 | 6.38 | -1.39 | 5.43x | 0.0% | 0.0% |
| `2024-01-01` | Cumulative DD | +3.45 | +1.15 | 0.374 | 4.15 | -0.97 | 2.05x | 0.0% | 0.0% |

## Governance & Risk Gates

- **Gates Passed**: `8/9` -> `{"comp_dd_le_10pct": true, "worst_day_gt_minus_5pct": true, "sharpe_ge_1_5": true, "cost_1_5x_positive": true, "dsr_disc_ge_0_95": true, "pbo_le_0_30": true, "adversarial_gate_passed": true, "beats_naive_switcher": true, "annual_return_ge_30r_full": false}`
- **DSR (Discovery)**: `0.999966` | **PBO (Discovery 8-fold)**: `0.1000`
- **Adversarial Stress Score**: `0.6401` (`PASS=True`)
- **Cost 1.5x Same-Path Total Return**: `+554.11%`
- **5 Structural Edges Composite**: `73.1/100`
