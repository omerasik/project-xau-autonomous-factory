# PROJECT XAU — Phase 6 Self-Learning Journal (38 Families + 1.83B GPU + 6.43M Fine Sweep)

- **TRUE Cumulative Backtests (`N_trials`)**: `1,911,229,717`
- **Pools**: Base25=`1595` | P4=`1038` | P5=`1017` | Colab_GPU_v4=`191` | Fine_AVX512=`1042` | Families=`38`
- **Durable Survivors**: `684` | **By Source**: `{"phase6_fine": 192, "colab_gpu_v4": 101, "phase3_base25": 241, "phase4_alpha6": 76, "phase5_macro6": 74}`
- **Selected Sleeves (`16`)**: `{"phase6_fine": 5, "phase3_base25": 4, "colab_gpu_v4": 6, "phase4_alpha6": 1}` | **Classes**: `{"Metals": 1, "FX_Carry": 4, "US_Index": 4, "Energy": 2, "Crypto": 4, "FX_Major": 1}`
- **OOS Labeling**: `5th_generation_oos_after_v1_v2_v3_v4_v5` (NOT virgin holdout)

## Balanced LOO-CPCV PBO Reduction (Discovery Only)

| Step | Action | PBO Long | PBO Overlap | Mean OOS SR (Long) | # Sleeves |
| ---: | :--- | ---: | ---: | ---: | ---: |
| 0 | `BALANCED_INIT` | 0.7571 | 0.0000 | 0.5178 | 18 |
| 1 | `SWAP EURUSD_d84f8dda81b3dc14 -> EURUSD_5d57f4123eb3473f` | 0.5857 | 0.0000 | 0.6156 | 18 |
| 2 | `SWAP EURUSD_13ae91a77cad614f -> USDJPY_7ffab1bb9daecc94` | 0.5143 | 0.0000 | 0.6679 | 18 |
| 3 | `DROP XAUUSD_70dfe69ec6b1b831` | 0.3429 | 0.0000 | 0.7251 | 17 |
| 4 | `DROP GBPJPY_bf3688f7e41ba064` | 0.2429 | 0.0000 | 0.7642 | 16 |

## Selected GPU / Fine-Sweep Sleeves

- `XAUUSD_ec859ae212dac1c2` [phase6_fine] (1H `donchian_breakout` lb=120): Full=`+191.9R` Val=`-6.8R` Hold=`+60.4R` c1.5x=`+141.9R`
- `NSXUSD_8a35b16d7079c624` [colab_gpu_v4] (1H `ema_cross` lb=28): Full=`+204.2R` Val=`+33.0R` Hold=`-11.8R` c1.5x=`+167.0R`
- `NSXUSD_e0157f2997f31f7a` [colab_gpu_v4] (2H `zscore_mr` lb=120): Full=`+64.8R` Val=`-3.7R` Hold=`-14.4R` c1.5x=`+50.9R`
- `BCOUSD_d3f1ed650fc67fc3` [colab_gpu_v4] (4H `donchian_40` lb=None): Full=`+187.2R` Val=`-33.6R` Hold=`+23.7R` c1.5x=`+144.7R`
- `BCOUSD_53563e1178b4081e` [phase6_fine] (45m `path_sig_momentum` lb=None): Full=`+96.2R` Val=`+5.2R` Hold=`+1.0R` c1.5x=`+87.7R`
- `ETHUSDT_c4779a2a010b684a` [colab_gpu_v4] (3H `volatility_squeeze_breakout` lb=None): Full=`+289.2R` Val=`+0.8R` Hold=`-35.3R` c1.5x=`+229.5R`
- `BTCUSDT_4c3d6049a42aa4e1` [colab_gpu_v4] (4H `donchian_breakout` lb=120): Full=`+124.3R` Val=`+15.9R` Hold=`+0.7R` c1.5x=`+112.3R`
- `SPXUSD_6dbb2adbf7ca1d7b` [colab_gpu_v4] (12H `bb_reversion` lb=None): Full=`+49.1R` Val=`-11.1R` Hold=`+0.6R` c1.5x=`+39.2R`
- `SPXUSD_9b47f44b78131019` [phase6_fine] (12H `stat_arb_dxy` lb=None): Full=`+177.7R` Val=`+3.0R` Hold=`-7.0R` c1.5x=`+131.7R`
- `EURUSD_5d57f4123eb3473f` [phase6_fine] (6H `multi_horizon_hurst_switch` lb=None): Full=`+46.0R` Val=`+4.4R` Hold=`-11.1R` c1.5x=`+35.7R`
- `USDJPY_7ffab1bb9daecc94` [phase6_fine] (2H `vix_expansion_crisis_trend` lb=None): Full=`+103.5R` Val=`+18.9R` Hold=`-0.4R` c1.5x=`+85.8R`
