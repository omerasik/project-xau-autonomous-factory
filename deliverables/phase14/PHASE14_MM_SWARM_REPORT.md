# Phase 14 — Kurumsal Market-Maker & Hedge-Fund Alpha Swarm Raporu

- **Mod**: `PAPER_ONLY` (otonom canlı kod değişikliği kalıcı olarak `False`)
- **Kampanya ID**: `project_xau_phase14_mm_hedgefund_swarm`
- **Taranan Varlıklar**: `['BTCUSDT', 'ETHUSDT', 'XAUUSD']` | **Zaman Dilimleri**: `['1H', '2H', '4H', '6H', '8H', '12H']` | **Eşikler**: `[0.75, 1.0, 1.25]`
- **Aileler (6)**: `['mm_avellaneda_stoikov_inventory_skew', 'mm_ofi_liquidity_vacuum_snipe', 'hf_hawkes_self_exciting_momentum', 'hf_kalman_ou_stat_arb_spread', 'hybrid_champion_tsmom_mm_filter', 'hybrid_champion_trend_hawkes_boost']`
- **Bu Kampanya Deneme Sayısı**: `324,000` | **Kümülatif `N_trials`**: `4,405,221,741`
- **Süre**: `119.26 s`
- **Aşama Özeti (6-Kapılı Katı Discovery Hunisi)**: `{"total_evals": 324000, "plateau_candidates": 94, "cost_15x_20x_passed": 93, "exact_parity_passed": 93, "corr_passed": 93, "exported_survivors": 12}`
- **Çift-OOS Pozitif (2022–2023 VE 2024–2026 > 0R)**: **`6/12`**

## Aile Bazlı Discovery Hunisi

| Aile | Deneme | Ort. Disc Sinyal | 3x3 Plato | 1.5x/2.0x Maliyet | Decimal Parity | Korelasyon (<0.35) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `mm_avellaneda_stoikov_inventory_skew` | 54,000 | 1351.2 | 12 | 12 | 12 | 12 |
| `mm_ofi_liquidity_vacuum_snipe` | 54,000 | 616.9 | 13 | 13 | 13 | 13 |
| `hf_hawkes_self_exciting_momentum` | 54,000 | 1024.1 | 18 | 17 | 17 | 17 |
| `hf_kalman_ou_stat_arb_spread` | 54,000 | 161.5 | 16 | 16 | 16 | 16 |
| `hybrid_champion_tsmom_mm_filter` | 54,000 | 415.5 | 17 | 17 | 17 | 17 |
| `hybrid_champion_trend_hawkes_boost` | 54,000 | 592.3 | 18 | 18 | 18 | 18 |

## Kilitlenmiş Top-12 Discovery Adaylarının Tek Atışlık Virgin OOS Sonuçları

| Sleeve ID | Varlık | TF | Aile | Eşik | SL / Çıkış | Disc R (tr) | Virgin Val 22–23 R (tr) | Virgin Hold 24–26 R (tr) | Max Corr | Parity | Çift-OOS |
| :--- | :--- | :--- | :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | :---: |
| `ETHUSDT_8H_hybrid_champion_tr_f49e2393` | `ETHUSDT` | `8H` | `hybrid_champion_trend_hawkes_boost` | 1.25 | `fixed_pct:2.5` / `trail_3.0_s0.5` | +122.37 (112) | +0.29 (60) | +36.24 (106) | 0.209 | `1.42e-14` | **EVET** |
| `ETHUSDT_8H_hybrid_champion_ts_4ffea8cd` | `ETHUSDT` | `8H` | `hybrid_champion_tsmom_mm_filter` | 1.00 | `atr:1.75` / `time_48_tp5.0R` | +50.60 (52) | +2.77 (21) | +1.22 (33) | 0.177 | `7.11e-15` | **EVET** |
| `BTCUSDT_6H_hf_hawkes_self_exc_f5e5d1e8` | `BTCUSDT` | `6H` | `hf_hawkes_self_exciting_momentum` | 0.75 | `fixed_pct:1.5` / `fixed_8.0R` | +157.37 (274) | -13.88 (109) | +11.46 (161) | 0.247 | `0.00e+00` | **HAYIR** |
| `BTCUSDT_2H_hybrid_champion_ts_2adab789` | `BTCUSDT` | `2H` | `hybrid_champion_tsmom_mm_filter` | 1.25 | `atr:3.0` / `be1.5_2.5R` | +48.55 (86) | -1.12 (40) | -1.75 (57) | 0.233 | `7.11e-15` | **HAYIR** |
| `BTCUSDT_1H_hf_hawkes_self_exc_bdc70ef5` | `BTCUSDT` | `1H` | `hf_hawkes_self_exciting_momentum` | 1.25 | `atr:3.0` / `ptp1.5_50_7.0R` | +65.08 (273) | -16.11 (140) | -15.43 (212) | 0.293 | `0.00e+00` | **HAYIR** |
| `BTCUSDT_4H_hf_hawkes_self_exc_85f57ba9` | `BTCUSDT` | `4H` | `hf_hawkes_self_exciting_momentum` | 1.25 | `atr:2.25` / `time_16_tp4.0R` | +51.84 (269) | +9.32 (125) | +17.71 (189) | 0.301 | `2.84e-14` | **EVET** |
| `BTCUSDT_8H_hf_hawkes_self_exc_be2acdf5` | `BTCUSDT` | `8H` | `hf_hawkes_self_exciting_momentum` | 1.25 | `atr:0.75` / `fixed_1.5R` | +54.37 (221) | +17.78 (95) | +10.53 (128) | 0.211 | `2.84e-14` | **EVET** |
| `ETHUSDT_12H_hf_hawkes_self_exc_47cecb0f` | `ETHUSDT` | `12H` | `hf_hawkes_self_exciting_momentum` | 1.25 | `fixed_pct:3.0` / `sig_exit_trail2.5` | +89.04 (94) | +10.57 (41) | +30.97 (73) | 0.201 | `5.68e-14` | **EVET** |
| `BTCUSDT_6H_hybrid_champion_tr_827a5835` | `BTCUSDT` | `6H` | `hybrid_champion_trend_hawkes_boost` | 1.25 | `atr:1.0` / `fixed_8.0R` | +88.55 (123) | -0.62 (72) | +26.82 (105) | 0.223 | `1.42e-14` | **HAYIR** |
| `BTCUSDT_4H_hybrid_champion_tr_effd921d` | `BTCUSDT` | `4H` | `hybrid_champion_trend_hawkes_boost` | 0.75 | `atr:2.0` / `ptp1.0_50_5.0R` | +25.46 (172) | -5.65 (92) | -0.51 (149) | 0.274 | `2.49e-14` | **HAYIR** |
| `BTCUSDT_1H_hybrid_champion_ts_6566a20e` | `BTCUSDT` | `1H` | `hybrid_champion_tsmom_mm_filter` | 0.75 | `atr:3.25` / `be2.0_5.0R` | +66.44 (191) | -8.22 (85) | -6.79 (165) | 0.265 | `2.84e-14` | **HAYIR** |
| `BTCUSDT_8H_hybrid_champion_tr_eb317553` | `BTCUSDT` | `8H` | `hybrid_champion_trend_hawkes_boost` | 1.25 | `fixed_pct:1.5` / `trail_3.5_s0.0` | +145.40 (110) | +52.89 (60) | +46.10 (90) | 0.287 | `0.00e+00` | **EVET** |

## Dürüst Değerlendirme Notu

- Virgin OOS dönemleri (`2022-2023` ve `2024-2026`) parametre seçimi ve eşik kalibrasyonundan tamamen izole tutulmuştur.
- Hem kazanan hem de başarısız olan tüm adaylar `mm_swarm_summary.json` ve `virgin_sleeves/` dizinine eksiksiz olarak kaydedilmiştir; geriye dönük eleme veya filtre gevşetmesi yapılmamıştır.
- Bu aşamadaki tüm çıktılar yalnızca araştırma / `PAPER_ONLY` amaçlıdır.
