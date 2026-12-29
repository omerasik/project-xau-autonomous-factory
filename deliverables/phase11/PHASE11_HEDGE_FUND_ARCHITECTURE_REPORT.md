# PROJECT XAU — Phase 11: Adaptive Alpha Discovery & Champion–Challenger Raporu

- **Durum**: `REJECTED_RESEARCH_ONLY` (`12/13` hard-truth kapı geçti; başarısız: `['annual_return_ge_30r_full']`)
- **Toplam Kümülatif Backtest (N_trials)**: `4,403,967,024` (4.40B gerçek + `283` Phase 11 ABM keşfi)
- **Veri Modu**: `exact_decimal_79_sleeve_ledgers_no_fred_offline` (`79` Exact Decimal sleeve × `7942` UTC gün)
- **Yönetişim Güvenliği**: `PAPER_ONLY` | Otonom canlı kod değişikliği engelli: `True`

## 1. Strateji Değiştirme Mekanizması Meta-Backtesti (2004–2026)
| Varyant | Mean R/y | Sharpe | CompDD % | Peak2Trough DD % | Worst Day % |
|---|---:|---:|---:|---:|---:|
| `PHASE11_CHAMPION_CHALLENGER_EXP3` | +26.71 | +2.02 | 9.01% | 7.10% | -3.74% |
| `PHASE10_WFO_COV_EXP3` | +25.87 | +2.15 | 9.13% | 7.54% | -3.74% |
| `PHASE11_FROZEN_CHAMPIONS_CONTROL` | +25.79 | +2.14 | 12.62% | 7.54% | -3.74% |
| `PHASE11_NAIVE_GREEDY_SWITCHER` | +11.80 | +1.13 | 14.43% | 7.40% | -3.59% |

- **Meta Verdict**: `PARTIAL_UPLIFT` | Challenger Swap Sayısı: `15` | Promotion Win-Rate (126g ileri): `0.6667` (10/15)
- **Frozen Kontrol'e göre Fark**: Sharpe `-0.125`, Annual R `+0.92%`
- **Naive Greedy Switcher'a göre Fark**: Sharpe `+0.884`, Annual R `+14.91%`

## 2. 13 Kurumsal Metrik (`PHASE11_CHAMPION_CHALLENGER_EXP3`)
| Metrik | Değer |
|---|---:|
| `cagr_comp_pct` | `29.49` |
| `mean_annual_return_fixed_pct` | `26.71` |
| `sharpe_ratio` | `2.018` |
| `sortino_ratio` | `5.1464` |
| `calmar_comp` | `3.2733` |
| `max_dd_compounding_pct` | `9.01` |
| `profit_factor` | `1.7225` |
| `expectancy_daily_pct` | `0.0772` |
| `expectancy_trade_r` | `0.2577` |
| `cvar_95_daily_pct` | `-1.0087` |
| `cvar_99_daily_pct` | `-1.5909` |
| `deflated_sharpe_ratio` | `0.999983` |
| `pbo` | `0.1` |
| `mean_pairwise_sleeve_corr` | `0.006` |
| `effective_n_uncorrelated_bets` | `15.883` |
| `estimated_portfolio_capacity_usd` | `10241251256.23` |
| `small_cap_advantage_score` | `0.5285` |
| `alpha_half_life_days` | `None` |
| `performance_decay_alert` | `False` |

## 3. 5 Yapısal Avantaj (Five Structural Edges) Skorkartı
| Avantaj | Skor (0–100) | Kanıt |
|---|---:|---|
| `information_edge` | **86.0** | 16 verified data streams, 9 causal drivers confirmed |
| `analytical_edge` | **91.5** | 43 families, DSR=1.000, Sharpe=2.02, PBO=0.100 |
| `structural_edge` | **81.0** | Neff=15.88 bets, CompDD=9.01%, PF=1.72, adv_survival=66.4% |
| `capacity_edge` | **52.0** | small_cap_adv=0.53, est_capacity=$10,241,251,256 |
| `adaptive_edge` | **55.0** | meta_sharpe_uplift=-0.13, challenger_win_rate=66.7%, decay_alert=False |
| **`composite_edge_score`** | **73.1** | Beş yapısal avantaj ortalaması |

## 4. Adversarial Oyun Teorisi Stres Testi
- **Nash Equilibrium Sharpe**: `1.0711` | **Survival Score**: `0.6639` | **Gate Passed**: `True`
| Senaryo | Sharpe | Total Ret % | CompDD % |
|---|---:|---:|---:|
| `copycat_crowding_decay` | +1.11 | +2514.4% | 21.01% |
| `predatory_stop_hunt` | +1.07 | +4437.3% | 22.99% |
| `liquidity_crisis_cost_surge` | +1.55 | +19645.3% | 10.80% |
| `adversarial_block_bootstrap_p10` | +1.50 | +14203.1% | 16.53% |

## 5. ABM Katılımcı Davranışı, 43-Aile Parity & Double-ML Nedensellik
- **ABM Bar**: `1800` | Zorunlu Likidasyon Akışı Bar: `107` | Stop-Hunt Bar: `107`
- **Exact Decimal vs C AVX-512 Maks |ΔR| (6 Yeni Aile)**: `0.00e+00`
- **Doğrulanan Nedensel Sürücüler (Double-ML + Sembolik)**: `9`
| Değişken | Raw β | Causal θ | t-stat | Retention | Env Invariance | Mekanizma |
|---|---:|---:|---:|---:|---:|---|
| `vpin_toxicity_z` | -0.00025 | -0.00026 | -2.03 | 1.03 | 0.40 | `NOISE` |
| `kyle_lambda_z` | -0.00005 | -0.00005 | -0.30 | 1.07 | 0.32 | `NOISE` |
| `forced_liq_pressure` | -0.00002 | +0.00022 | +0.65 | 0.00 | 0.29 | `NOISE` |
| `algo_crowding_sync` | -0.00194 | -0.00300 | -5.08 | 1.55 | 0.63 | `GENUINE_STRUCTURAL_DRIVER` |
| `gamma_pin_magnet` | -0.00534 | -0.00541 | -5.99 | 1.01 | 0.64 | `GENUINE_STRUCTURAL_DRIVER` |
| `carry_funding_crowding` | -0.00137 | -0.00098 | -4.81 | 0.72 | 0.79 | `GENUINE_STRUCTURAL_DRIVER` |
| `abm_gt_forced_liq_flow` | -0.00260 | -0.00238 | -4.30 | 0.91 | 0.82 | `GENUINE_STRUCTURAL_DRIVER` |

## 6. Görseller
- `phase11_champion_challenger_meta_backtest.png`
- `phase11_probabilistic_regimes_and_decay.png`
- `phase11_participant_alpha_and_capacity.png`
- `phase11_five_edges_scorecard.png`
