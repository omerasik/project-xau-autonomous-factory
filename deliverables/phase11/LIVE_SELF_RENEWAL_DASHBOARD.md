# PROJECT XAU — Canlı Kendini Yenileyen Strateji Kontrol Paneli (`PAPER_ONLY`)

- **Güncelleme (UTC):** `2026-12-29 22:58:54 UTC` | **Mod:** `PAPER_ONLY` | **Otonom Canlı Kod Değişikliği:** `False`
- **Kayıtlı Kümülatif Deneme (`N_trials`):** `4,403,967,072` (başarısız deneyler dahil!)
- **Aktif Champion:** `16` | **Shadow Challenger:** `68` | **Bekleyen Terfi Teklifi:** `1` | **Emekli Arşiv:** `0`

## 1. Güncel Olasılıksal Rejim & Risk Durumu
- **Baskın Rejim:** `BEAR_TREND` | **Kill-Switch:** `NORMAL` | **Risk Çarpanı:** `1.0` | **CompDD:** `0.3%`
- **5-Rejim Olasılık Dağılımı:** `BULL_TREND: 0.11`, `BEAR_TREND: 0.58`, `SIDEWAYS_RANGE: 0.19`, `HIGH_VOLATILITY: 0.11`, `LIQUIDITY_CRISIS: 0.01`

## 2. Aktif Champion Kadrosu (Dinamik EXP3 Ağırlıklı)
| Sleeve | Varlık | TF | Aile | Arketip | EXP3 Ağırlık | Decay Hazard | Sağlık |
|---|---|---|---|---|---:|---:|---|
| `BTCUSDT_d3d00572853fc031` | `BTCUSDT` | `30m` | `cross_horizon_tsmom_volscale` | `momentum` | `8.64%` | `0.004` | `HEALTHY` |
| `BCOUSD_101ce7549c92f095` | `BCOUSD` | `1H` | `ema_cross` | `trend` | `8.41%` | `0.000` | `HEALTHY` |
| `ETHUSDT_bd7b50792083fc71` | `ETHUSDT` | `4H` | `ema_cross` | `trend` | `8.41%` | `0.000` | `HEALTHY` |
| `NSXUSD_93c3b0d540bcd592` | `NSXUSD` | `12H` | `stat_arb_real_yield` | `stat_arb` | `7.68%` | `0.000` | `HEALTHY` |
| `XAUUSD_a3ba8a3bd12f0ced` | `XAUUSD` | `4H` | `ichimoku_trend` | `trend` | `7.28%` | `0.000` | `HEALTHY` |
| `NSXUSD_b09196e5a2702b53` | `NSXUSD` | `8H` | `bb_reversion` | `mean_reversion` | `7.11%` | `0.000` | `HEALTHY` |
| `SPXUSD_09dfe3d7246f8623` | `SPXUSD` | `1D` | `bb_reversion` | `mean_reversion` | `7.00%` | `0.000` | `HEALTHY` |
| `AUDJPY_990fc66981c0d89d` | `AUDJPY` | `1D` | `ema_cross` | `trend` | `6.89%` | `0.000` | `HEALTHY` |
| `XAUUSD_5165c5746cf31888` | `XAUUSD` | `1D` | `multi_horizon_hurst_switch` | `trend` | `6.89%` | `0.000` | `HEALTHY` |
| `GBPJPY_bf3688f7e41ba064` | `GBPJPY` | `8H` | `post_shock_fade` | `volatility_crisis` | `5.24%` | `0.000` | `HEALTHY` |
| `BCOUSD_6ad59737cc595ce3` | `BCOUSD` | `2H` | `ema_cross` | `trend` | `5.16%` | `0.607` | `WATCH` |
| `USDJPY_6eaab181d497d904` | `USDJPY` | `3H` | `vix_expansion_crisis_trend` | `volatility_crisis` | `5.14%` | `0.000` | `HEALTHY` |
| `SPXUSD_f2a6d09da6ba02ef` | `SPXUSD` | `2H` | `ema_cross` | `trend` | `4.83%` | `0.750` | `WATCH` |
| `USDJPY_5915ab4b1887f976` | `USDJPY` | `8H` | `ema_cross` | `trend` | `4.58%` | `0.750` | `WATCH` |
| `GBPJPY_0de53f93abc7db72` | `GBPJPY` | `1H` | `macd_mom` | `momentum` | `4.09%` | `0.750` | `WATCH` |
| `BTCUSDT_84bd87c1d33533f3` | `BTCUSDT` | `12H` | `bb_reversion` | `mean_reversion` | `2.64%` | `0.948` | `PROBATION_DEMOTE_REVIEW` |

## 3. Son Haftalık 7-Aşamalı Keşif Hunisi
| Aşama | Kalan Aday |
|---|---:|
| `1_generated` | `48` |
| `2_valid_compiled` | `48` |
| `3_cost_1_5x_and_trades` | `10` |
| `4_oos_split_positive` | `9` |
| `5_exact_decimal_reconciled` | `9` |
| `6_plateau_stable` | `8` |
| `7_adversarial_passed_shadow_admitted` | `5` |

## 4. Bekleyen / İşlenen Terfi Teklifleri (İnsan Onaylı)
| Proposal ID | Emekli Edilecek Champion | Önerilen Challenger | Hazard | T126 Sh | Ch T63 Sh | Corr | Durum |
|---|---|---|---:|---:|---:|---:|---|
| `a50fc64fa43efcd7` | `BTCUSDT_84bd87c1d33533f3` | `XAUUSD_feaf851d8f68ef3b` | `0.95` | `-4.69` | `+3.69` | `0.06` | `SHADOW_PROMOTED_PAPER_ONLY` |
