# PROJECT XAU — Phase 5 Self-Learning Journal (37 Families, Macro-Crisis & L/S Balanced)

- **Cumulative Exact Backtests (`N_trials`)**: `76,610,921`
- **Pools**: Base25=`1595` | P4_Alpha6=`1038` | P5_Macro6=`1017` | Unique Families=`37`
- **Durable Survivors**: `516` (`96` from Phase 5 macro-crisis alphas)
- **Selected Class Distribution**: `{"FX_Carry": 3, "US_Index": 4, "Energy": 2, "Crypto": 4, "Metals": 2, "FX_Major": 1}`
- **OOS Labeling**: `4th_generation_oos_after_v1_v2_v3_v4` (NOT virgin holdout)

## Balanced LOO-CPCV PBO Reduction (Discovery Only)

| Step | Action | PBO Long | PBO Overlap | Mean OOS SR (Long) | # Sleeves |
| ---: | :--- | ---: | ---: | ---: | ---: |
| 0 | `BALANCED_INIT` | 0.6714 | 0.4000 | 0.6009 | 16 |
| 1 | `SWAP EURUSD_13ae91a77cad614f -> EURUSD_5d57f4123eb3473f` | 0.4429 | 0.4000 | 0.7140 | 16 |
| 2 | `SWAP XAUUSD_d19d7d6200c09291 -> XAUUSD_b9c8bfa856da06c2` | 0.2429 | 0.4000 | 0.7579 | 16 |

## Phase 5 Macro-Crisis Alphas Selected

- None of the 6 Phase 5 macro-crisis alphas survived balanced LOO-CPCV selection.
