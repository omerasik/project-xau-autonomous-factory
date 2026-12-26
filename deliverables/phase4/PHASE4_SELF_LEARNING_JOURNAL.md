# PROJECT XAU — Phase 4 Self-Learning Journal (31 Families, Discovery ≤ 2021)

- **Cumulative Exact Backtests (`N_trials`)**: `75,210,773`
- **Base 25 Plateau Pool**: `1595` | **New 6 Alpha Pool**: `1038` | **Unique Families Tested**: `31`
- **Durable Discovery Survivors**: `420` (`111` from new causal alphas)
- **Durability Rejection Breakdown**: `{"cost_stress": 0, "era_consistency": 50, "dd_or_worst_yr": 66, "too_few_trades": 0}`
- **Genetic Threshold Evaluations (Discovery only)**: `1260`
- **OOS Labeling**: `3rd_generation_oos_after_v1_v2_v3` (NOT virgin holdout)

## Iterative Leave-One-Out CPCV PBO Reduction (Discovery Only)

| Step | Action | PBO Long | PBO Overlap | Mean OOS SR (Long) | # Sleeves |
| ---: | :--- | ---: | ---: | ---: | ---: |
| 0 | `INIT` | 0.5714 | 0.3500 | 0.6991 | 14 |
| 1 | `SWAP GBPJPY_5a4c08be3518609c -> AUDJPY_e77f3fbd7ffead2f` | 0.3714 | 0.3000 | 0.7579 | 14 |
| 2 | `DROP XAUUSD_d19d7d6200c09291` | 0.1714 | 0.4000 | 0.7988 | 13 |

## Macro Regime Occupancy (Strict `available_ts_ns < day_id`)

```json
{
  "NEUTRAL": 2029,
  "RISK_ON_EXPANSION": 2651,
  "RATE_HIKE_DOLLAR_SURGE": 1989,
  "HIGH_VIX_STRESS": 1004
}
```

## New Causal Alpha Sleeves Selected

- `BCOUSD_e0502d49f33dd6ea` (6H `volatility_squeeze_breakout`): Full=`+92.4R` Disc=`+106.2R` Val=`-7.1R` Hold=`-6.6R` c1.5x=`+80.3R`
- `NSXUSD_8dc48acf004b46fe` (1D `multi_horizon_hurst_switch`): Full=`+22.6R` Disc=`+24.9R` Val=`+1.4R` Hold=`-3.8R` c1.5x=`+17.8R`
- `AUDJPY_e892681907372bea` (1D `volatility_squeeze_breakout`): Full=`+86.4R` Disc=`+92.9R` Val=`+4.8R` Hold=`-11.3R` c1.5x=`+72.8R`
