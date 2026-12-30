"""Exports the compact, 100%-real JSON data bundle for the Project XAU Command Center.

Reads strictly from committed repository artifacts and sealed market datasets:
  - Phase 8 committed 79 Exact Decimal sleeves & WFO roster schedule
  - Phase 11 Champion-Challenger registry & renewal funnel telemetry
  - Phase 12 recovery-aware router benchmark & virgin participant-behavior survivors
  - Phase 13 GVZ/VRP Volatility Intelligence virgin survivors
  - Phase 14 MM/HF/Hybrid swarm summary (optional; automatically picked up when present)
  - Forward PAPER_ONLY snapshot (`deliverables/paper_forward/forward_paper_state.json`)
  - Sealed OHLCV datasets under `data/sealed/` for BTCUSDT, ETHUSDT, and XAUUSD

Enforces:
  - Hard-locked PAPER_ONLY safety flags (`allow_live_orders=false`, `autonomous_live_mutation_allowed=false`)
  - Zero NaN/Infinity values (`allow_nan=False`)
  - Compact payload strictly < 450 KB

Output:
  - `app_data/command_center_bundle.json`
"""

from __future__ import annotations

import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.run_phase11_alpha_discovery_validation import (
    _build_wfo_schedule_from_p8,
    _load_79_exact_decimal_sleeves,
)
from xau_factory.adaptive.phase11_engine import (
    _simulate_phase11_naive_greedy_switcher,
    simulate_phase11_champion_challenger_exp3,
)
from xau_factory.adaptive.phase12_engine import simulate_phase12_recovery_champion_challenger
from xau_factory.data.timeframes import resample_from_m1

NS_PER_DAY = 86_400_000_000_000
MAX_BUNDLE_BYTES = 450 * 1024
OUT_PATH = ROOT / "app_data" / "command_center_bundle.json"

BASE_FAMILY_LABELS: dict[str, str] = {
    "cross_horizon_tsmom_volscale": "Çoklu-Vade Trend Momentum",
    "ema_cross": "EMA Trend Kesişimi",
    "ichimoku_trend": "Ichimoku Trend",
    "multi_horizon_hurst_switch": "Çoklu-Vade Hurst Rejim",
    "bb_reversion": "Bollinger Ortalamaya Dönüş",
    "stat_arb_real_yield": "Reel Getiri Stat-Arb",
    "vix_expansion_crisis_trend": "VIX Kriz Trendi",
    "post_shock_fade": "Şok Sonrası Geri Dönüş",
    "macd_mom": "MACD Momentum",
    "macro_rate_trend_breakout": "Makro Faiz Trend Kırılımı",
    "dual_timeframe_macro_pullback": "Çift-Zaman Makro Geri Çekilme",
    "kalman_trend": "Kalman Trend",
    "pivot_bounce": "Pivot Sekme",
    "micro_clv_rev": "Mikro CLV Dönüş",
    "asymmetric_skew_trend": "Asimetrik Skew Trend",
    "liquidity_sweep_reversal": "Likidite Süpürme Dönüşü",
    "dealer_gamma_pin_exhaustion": "Market-Maker Gamma Pin",
    "flow_toxicity_vpin_absorption": "VPIN Emir Akışı Emilimi",
    "session_fix_rebalance_flow": "Seans Fiks Denge Akışı",
    "forced_liquidation_cascade_reversal": "Zorunlu Likidasyon Dönüşü",
    "crowded_algo_herding_contrarian": "Kalabalık Algo Karşıtı",
    "funding_carry_squeeze_asymmetry": "Funding / Carry Sıkışması",
    "vi_vrp_trend_filter": "Volatilite Risk Primi (VRP) Trend",
    "vi_adaptive_vol_hybrid": "Adaptif Volatilite Hibrit",
    "vi_vol_squeeze_breakout": "Volatilite Sıkışma Kırılımı",
    "vi_iv_spike_fade": "IV Sıçrama Geri Dönüş",
    "mm_avellaneda_stoikov_inventory_skew": "Avellaneda-Stoikov MM Envanter Skew",
    "mm_ofi_liquidity_vacuum_snipe": "OFI Likidite Vakumu & Avı",
    "hf_hawkes_self_exciting_momentum": "Hawkes Öz-Uyarımlı Momentum",
    "hf_kalman_ou_stat_arb_spread": "Kalman + OU İstatistiksel Arbitraj",
    "hybrid_champion_tsmom_mm_filter": "Hibrit Şampiyon: TSMOM + MM Filtresi",
    "hybrid_champion_trend_hawkes_boost": "Hibrit Şampiyon: Trend + Hawkes",
    # Additional Phase 8 / Registry families
    "donchian_breakout": "Donchian Kanal Kırılımı",
    "engulfing_confirm": "Yutan Mum Onaylı Trend",
    "entropy_breakout": "Entropi Kırılımı",
    "fft_cycle": "FFT Döngü Stratejisi",
    "hurst_breakout": "Hurst Kırılımı",
    "ou_reversion": "OU Ortalamaya Dönüş",
    "path_sig_momentum": "Yol-İmzası Momentum",
    "psar_trend": "Parabolic SAR Trend",
    "rsi_divergence": "RSI Uyumsuzluk Dönüşü",
    "short_bias_breakdown_momentum": "Düşüş Yönlü Kırılım Momentumu",
    "stat_arb_dxy": "DXY Stat-Arb",
    "vol_adjusted_carry_momentum": "Vol-Ayarlı Carry Momentum",
    "volatility_regime_mean_reversion": "Volatilite Rejim Ort. Dönüş",
    "volatility_squeeze_breakout": "Volatilite Sıkışma Kırılımı",
    "zscore_mr": "Z-Skor Ortalamaya Dönüş",
}

REGIME_LABELS_TR: dict[str, str] = {
    "BULL_TREND": "Boğa Trendi",
    "BEAR_TREND": "Ayı Trendi",
    "SIDEWAYS_RANGE": "Yatay Bant",
    "HIGH_VOLATILITY": "Yüksek Volatilite",
    "LIQUIDITY_CRISIS": "Likidite Krizi",
}

SEALED_PRICE_SOURCES: dict[str, Path] = {
    "BTCUSDT": ROOT / "data" / "sealed" / "multi_asset" / "BTCUSDT_15m_utc.parquet",
    "ETHUSDT": ROOT / "data" / "sealed" / "multi_asset" / "ETHUSDT_15m_utc.parquet",
    "XAUUSD": ROOT / "data" / "sealed" / "xauusd_m1_utc.parquet",
}


def _read_json(path: Path, default: Any = None) -> Any:
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def _finite_float(val: Any, default: float = 0.0, ndigits: int | None = None) -> float:
    try:
        x = float(val)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(x):
        return default
    return round(x, ndigits) if ndigits is not None else x


def _opt_finite_float(val: Any, ndigits: int = 2) -> float | None:
    if val is None:
        return None
    try:
        x = float(val)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(x):
        return None
    return round(x, ndigits)


def _sanitize_json(obj: Any) -> Any:
    """Recursively replace NaN/Infinity floats and numpy scalars with JSON-safe values."""
    if obj is None or isinstance(obj, (bool, str, int)):
        return obj
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        x = float(obj)
        return x if math.isfinite(x) else 0.0
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return [_sanitize_json(v) for v in obj.tolist()]
    return str(obj)


def _label_for_family(fam: str, family_labels: dict[str, str]) -> str:
    fam = str(fam or "").strip()
    if not fam:
        return "Bilinmeyen Strateji"
    if fam in family_labels:
        return family_labels[fam]
    nice = fam.replace("_", " ").title()
    family_labels[fam] = nice
    return nice


def _did_to_ym(did: int) -> str:
    return datetime.fromtimestamp(int(did) * 86400, tz=timezone.utc).strftime("%Y-%m")


def _ns_to_ts(ts_ns: int, include_time: bool = True) -> str:
    fmt = "%Y-%m-%d %H:%M" if include_time else "%Y-%m-%d"
    return datetime.fromtimestamp(int(ts_ns) // 1_000_000_000, tz=timezone.utc).strftime(fmt)


def _parse_utc_str_to_ns(ts_str: str | None) -> int | None:
    if not ts_str:
        return None
    s = str(ts_str).strip()
    if s.endswith(" UTC"):
        s = s[:-4].strip()
    try:
        ts = pd.Timestamp(s, tz="UTC")
        return int(ts.value)
    except Exception:
        return None


def _fmt_utc_str(ts_str: str | None, include_time: bool = True) -> str | None:
    ns = _parse_utc_str_to_ns(ts_str)
    if ns is None:
        return None
    return _ns_to_ts(ns, include_time=include_time)


def _empirical_mc_pool(arr: np.ndarray, target: int = 80, ndigits: int = 5) -> list[float]:
    clean = np.asarray([float(x) if math.isfinite(float(x)) else 0.0 for x in arr], dtype=np.float64)
    if clean.size == 0:
        return []
    if clean.size <= target:
        return [round(float(x), ndigits) for x in clean]
    qs = (np.arange(target, dtype=np.float64) + 0.5) / float(target)
    sampled = np.quantile(clean, qs, method="nearest")
    return [round(float(x), ndigits) for x in sampled]


def _build_portfolio_monthly_and_mc(
    root: Path,
    p12_sum: dict[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, list[float]]]:
    """Run real Phase 12 / Phase 11 / Frozen / Naive routers and aggregate monthly returns."""
    p8_sum = _read_json(root / "deliverables" / "phase8" / "phase8_validation_summary.json", {})
    fred_p = root / "data" / "sealed" / "fred_macro_causal.parquet"
    fred_df = pd.read_parquet(fred_p) if fred_p.exists() else None

    daily_1x, daily_15x, start_days, sleeve_classes, _, _ = _load_79_exact_decimal_sleeves()
    schedule, disc_cols, disc_w0 = _build_wfo_schedule_from_p8(daily_1x, p8_sum, start_days)
    tv = _finite_float(p12_sum.get("part_b_benchmark", {}).get("target_ann_vol_used", 0.27), 0.27)

    p12_res = simulate_phase12_recovery_champion_challenger(
        daily_df=daily_1x,
        roster_schedule=schedule,
        active_start_days=start_days,
        macro_df_causal=fred_df,
        sleeve_classes=sleeve_classes,
        daily_df_cost15x=daily_15x,
        enable_intra_year_challenger_swap=True,
        review_step_days=252,
        max_corr=0.28,
        decay_weight_damp=0.08,
        crisis_throttle_strength=0.15,
        max_class_weight=0.32,
        enable_recovery_unlock=True,
        eta=5.0,
        target_ann_vol=tv,
        max_scale=6.5,
        obs_per_year_est=330.0,
        pause_next_day_thresh=-0.03,
    )
    p11_res = simulate_phase11_champion_challenger_exp3(
        daily_df=daily_1x,
        roster_schedule=schedule,
        active_start_days=start_days,
        macro_df_causal=fred_df,
        sleeve_classes=sleeve_classes,
        daily_df_cost15x=daily_15x,
        enable_intra_year_challenger_swap=True,
        review_step_days=252,
        max_corr=0.28,
        decay_weight_damp=0.08,
        crisis_throttle_strength=0.15,
        eta=5.0,
        target_ann_vol=0.278,
        max_scale=6.5,
        obs_per_year_est=330.0,
        pause_next_day_thresh=-0.03,
    )
    frozen_sched = [(int(daily_1x.index[0]), disc_cols, disc_w0)]
    frozen_res = simulate_phase11_champion_challenger_exp3(
        daily_df=daily_1x,
        roster_schedule=frozen_sched,
        active_start_days=start_days,
        macro_df_causal=fred_df,
        sleeve_classes=sleeve_classes,
        daily_df_cost15x=daily_15x,
        enable_intra_year_challenger_swap=False,
        review_step_days=252,
        max_corr=0.28,
        decay_weight_damp=0.08,
        crisis_throttle_strength=0.15,
        eta=5.0,
        target_ann_vol=0.278,
        max_scale=6.5,
        obs_per_year_est=330.0,
        pause_next_day_thresh=-0.03,
    )
    naive_res = _simulate_phase11_naive_greedy_switcher(
        daily_df=daily_1x,
        active_start_days=start_days,
        macro_df_causal=fred_df,
        target_ann_vol=0.278,
        max_scale=6.5,
        obs_per_year_est=330.0,
        pause_next_day_thresh=-0.03,
    )

    dids = np.asarray(p12_res["day_ids"], dtype=np.int64)
    r_p12 = np.asarray(p12_res["daily_returns"], dtype=np.float64)
    r_p11 = np.asarray(p11_res["daily_returns"], dtype=np.float64)
    r_frz = np.asarray(frozen_res["daily_returns"], dtype=np.float64)
    r_nve = np.asarray(naive_res["daily_returns"], dtype=np.float64)

    eq_p12 = np.asarray(p12_res["equity_comp"], dtype=np.float64)
    pk_p12 = np.maximum.accumulate(np.maximum(eq_p12, 1e-6))
    dd_p12 = (pk_p12 - eq_p12) / pk_p12 * 100.0

    probs = np.asarray(p12_res.get("regime_prob_history", np.zeros((len(dids), 5))), dtype=np.float64)
    reg_names_raw = p12_res.get("regime_names", {})
    reg_names: dict[int, str] = {}
    for k, v in reg_names_raw.items():
        try:
            reg_names[int(k)] = str(v)
        except (TypeError, ValueError):
            continue

    dt_idx = pd.to_datetime(dids * 86400, unit="s", utc=True)
    yms = dt_idx.strftime("%Y-%m").to_numpy()

    df_m = pd.DataFrame(
        {
            "ym": yms,
            "r": r_p12 * 100.0,
            "p11_r": r_p11 * 100.0,
            "frozen_r": r_frz * 100.0,
            "naive_r": r_nve * 100.0,
            "dd_pct": dd_p12,
        }
    )

    monthly_rows: list[dict[str, Any]] = []
    for ym, grp in df_m.groupby("ym", sort=True):
        if ym < "2004-01" or ym > "2026-12":
            continue
        row_idx = grp.index.to_numpy(np.int64)
        if probs.ndim == 2 and probs.shape[0] == len(dids) and probs.shape[1] > 0:
            mean_p = np.nanmean(probs[row_idx], axis=0)
            dom_id = int(np.argmax(np.nan_to_num(mean_p, nan=0.0)))
            dom_reg = reg_names.get(dom_id, "SIDEWAYS_RANGE")
        else:
            dom_reg = "SIDEWAYS_RANGE"
        monthly_rows.append(
            {
                "ym": str(ym),
                "r": _finite_float(grp["r"].sum(), 0.0, 2),
                "p11_r": _finite_float(grp["p11_r"].sum(), 0.0, 2),
                "frozen_r": _finite_float(grp["frozen_r"].sum(), 0.0, 2),
                "naive_r": _finite_float(grp["naive_r"].sum(), 0.0, 2),
                "dd_pct": _finite_float(grp["dd_pct"].max(), 0.0, 2),
                "regime": dom_reg,
            }
        )

    cut_2022 = int(pd.Timestamp("2022-01-01", tz="UTC").value // NS_PER_DAY)
    cut_2024 = int(pd.Timestamp("2024-01-01", tz="UTC").value // NS_PER_DAY)
    mc_pools = {
        "oos_2024_2026": _empirical_mc_pool(r_p12[dids >= cut_2024], target=80, ndigits=5),
        "oos_2022_2026": _empirical_mc_pool(r_p12[dids >= cut_2022], target=80, ndigits=5),
        "full_2004_2026": _empirical_mc_pool(r_p12, target=80, ndigits=5),
    }
    return monthly_rows, mc_pools


def _compute_csv_stats_and_monthly(
    csv_p: Path,
    disc_cut: int,
    val_end: int,
    monthly_digits: int = 3,
) -> tuple[dict[str, Any], list[list[Any]], pd.DataFrame]:
    df = pd.read_csv(csv_p)
    if df.empty:
        return (
            {
                "disc_r": 0.0,
                "val_r": 0.0,
                "hold_r": 0.0,
                "oos_r": 0.0,
                "pf": 0.0,
                "wr": 0.0,
                "n_trades": 0,
            },
            [],
            df,
        )

    exit_ns = df["exit_ts_ns"].to_numpy(np.int64)
    dids = exit_ns // NS_PER_DAY
    rr = np.nan_to_num(df["realized_r"].to_numpy(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    gp = float(np.sum(rr[rr > 0]))
    gl = float(-np.sum(rr[rr < 0]))
    disc_r = round(float(np.sum(rr[dids <= disc_cut])), 2)
    val_r = round(float(np.sum(rr[(dids > disc_cut) & (dids <= val_end)])), 2)
    hold_r = round(float(np.sum(rr[dids > val_end])), 2)
    oos_r = round(val_r + hold_r, 2)
    pf = round(gp / gl, 2) if gl > 1e-9 else (9.9 if gp > 0 else 0.0)
    wr = round(float(np.mean(rr > 0) * 100.0), 1)

    yms = pd.to_datetime(exit_ns, unit="ns", utc=True).strftime("%Y-%m").to_numpy()
    m_mask = (yms >= "2018-01") & (yms <= "2026-12")
    monthly_r: list[list[Any]] = []
    if np.any(m_mask):
        mdf = pd.DataFrame({"ym": yms[m_mask], "r": rr[m_mask]})
        for ym, g in mdf.groupby("ym", sort=True):
            monthly_r.append([str(ym), _finite_float(g["r"].sum(), 0.0, monthly_digits), int(len(g))])

    stats = {
        "disc_r": _finite_float(disc_r, 0.0, 2),
        "val_r": _finite_float(val_r, 0.0, 2),
        "hold_r": _finite_float(hold_r, 0.0, 2),
        "oos_r": _finite_float(oos_r, 0.0, 2),
        "pf": _finite_float(pf, 0.0, 2),
        "wr": _finite_float(wr, 0.0, 1),
        "n_trades": int(len(df)),
    }
    return stats, monthly_r, df


def _resolve_p14_csv(root: Path, s: dict[str, Any]) -> Path | None:
    sid = str(s.get("sleeve_id", ""))
    candidates: list[Path] = []
    if s.get("trades_csv"):
        p = Path(str(s["trades_csv"]))
        candidates.append(p if p.is_absolute() else (root / p))
    candidates.extend(
        [
            root / "deliverables" / "phase14" / "virgin_sleeves" / sid / "trades_exact_decimal.csv",
            root / "deliverables" / "phase14" / "sleeves" / sid / "trades_exact_decimal.csv",
            root / "deliverables" / "phase14" / "mm_sleeves" / sid / "trades_exact_decimal.csv",
        ]
    )
    for c in candidates:
        if c.exists():
            return c
    return None


def _collect_strategies_and_csv_index(
    root: Path,
    reg: dict[str, Any],
    p12_sum: dict[str, Any],
    p13_sum: dict[str, Any],
    p14_sum: dict[str, Any] | None,
    family_labels: dict[str, str],
) -> tuple[list[dict[str, Any]], dict[str, list[dict[str, Any]]]]:
    """Collect all requested strategy rows + symbol-indexed trade sources for price charts."""
    disc_cut = int(pd.Timestamp("2021-12-31", tz="UTC").value // NS_PER_DAY)
    val_end = int(pd.Timestamp("2023-12-31", tz="UTC").value // NS_PER_DAY)

    champ_meta = reg.get("ACTIVE_CHAMPIONS", {})
    shadow_meta = reg.get("SHADOW_CHALLENGERS", {})
    active_champs = set(champ_meta.keys())

    champs: list[dict[str, Any]] = []
    shadows_all: list[dict[str, Any]] = []
    p12_rows: list[dict[str, Any]] = []
    p13_rows: list[dict[str, Any]] = []
    p14_rows: list[dict[str, Any]] = []

    chart_csv_sources: dict[str, list[dict[str, Any]]] = {sym: [] for sym in SEALED_PRICE_SOURCES}

    def _register_chart_csv(sym: str, csv_p: Path, fam: str, role: str, priority: int) -> None:
        if sym in chart_csv_sources:
            chart_csv_sources[sym].append(
                {"csv_p": csv_p, "fam": fam, "role": role, "priority": priority}
            )

    # 1. Phase 8 committed 79 Exact Decimal sleeves
    p8_dir = root / "deliverables" / "phase8" / "sleeves"
    if p8_dir.exists():
        for sdir in sorted(p8_dir.iterdir()):
            csv_p = sdir / "trades_exact_decimal.csv"
            gen_p = sdir / "genome.json"
            if not csv_p.exists() or not gen_p.exists():
                continue
            sid = sdir.name
            g = _read_json(gen_p, {})
            sym = str(g.get("risk_management", {}).get("symbol", sid.split("_")[0])).upper()
            tf = str(g.get("timeframe", {}).get("entry_tf", "4H"))
            fam = str(g.get("entry_model", {}).get("family", ""))
            title_tr = _label_for_family(fam, family_labels)
            is_ch = sid in active_champs
            grp = "Aktif Champion" if is_ch else "Shadow Challenger"
            st, monthly_r, _ = _compute_csv_stats_and_monthly(csv_p, disc_cut, val_end)
            meta = champ_meta.get(sid, shadow_meta.get(sid, {}))
            entry = {
                "sid": sid,
                "sym": sym,
                "tf": tf,
                "fam": fam,
                "title_tr": title_tr,
                "grp": grp,
                "w_pct": _finite_float(meta.get("exp3_weight", 0.0) * 100.0, 0.0, 2) if is_ch else 0.0,
                "health": str(meta.get("health_status", "HEALTHY" if is_ch else "CHALLENGER")),
                "hazard": _finite_float(meta.get("decay_hazard", 0.0), 0.0, 3),
                **st,
                "dual_oos": bool(st["val_r"] > 0 and st["hold_r"] > 0),
                "monthly_r": monthly_r,
            }
            if is_ch:
                champs.append(entry)
                _register_chart_csv(sym, csv_p, fam, "CHAMPION", priority=1)
            else:
                shadows_all.append(entry)
                _register_chart_csv(sym, csv_p, fam, "CHALLENGER", priority=5)

    champs.sort(key=lambda x: (-x["w_pct"], -x["oos_r"]))
    shadows_top = sorted(shadows_all, key=lambda x: -x["oos_r"])[:16]

    # 2. Phase 12 virgin participant-behavior survivors
    for s in p12_sum.get("part_a_virgin_discovery", {}).get("survivors", []):
        sid = str(s["sleeve_id"])
        csv_p = root / "deliverables" / "phase12" / "virgin_sleeves" / sid / "trades_exact_decimal.csv"
        if not csv_p.exists():
            continue
        sym = str(s["symbol"]).upper()
        tf = str(s["timeframe"])
        fam = str(s["family"])
        title_tr = _label_for_family(fam, family_labels)
        st, monthly_r, _ = _compute_csv_stats_and_monthly(csv_p, disc_cut, val_end)
        dual = bool(st["val_r"] > 0 and st["hold_r"] > 0)
        p12_rows.append(
            {
                "sid": sid,
                "sym": sym,
                "tf": tf,
                "fam": fam,
                "title_tr": title_tr,
                "grp": "Bakir Phase 12",
                "w_pct": 0.0,
                "health": "DUAL_OOS_OK" if dual else "OOS_FAIL",
                "hazard": 0.0,
                **st,
                "dual_oos": dual,
                "monthly_r": monthly_r,
            }
        )
        _register_chart_csv(sym, csv_p, fam, "P12_VIRGIN", priority=4)

    # 3. Phase 13 virgin GVZ/VRP Volatility Intelligence survivors
    for s in p13_sum.get("survivors", []):
        sid = str(s["sleeve_id"])
        csv_p = root / "deliverables" / "phase13" / "virgin_sleeves" / sid / "trades_exact_decimal.csv"
        if not csv_p.exists():
            continue
        sym = str(s["symbol"]).upper()
        tf = str(s["timeframe"])
        fam = str(s["family"])
        title_tr = _label_for_family(fam, family_labels)
        st, monthly_r, _ = _compute_csv_stats_and_monthly(csv_p, disc_cut, val_end)
        dual = bool(st["val_r"] > 0 and st["hold_r"] > 0)
        p13_rows.append(
            {
                "sid": sid,
                "sym": sym,
                "tf": tf,
                "fam": fam,
                "title_tr": title_tr,
                "grp": "Bakir Phase 13 GVZ/VRP",
                "w_pct": 0.0,
                "health": "DUAL_OOS_OK" if dual else "OOS_FAIL",
                "hazard": 0.0,
                **st,
                "dual_oos": dual,
                "monthly_r": monthly_r,
            }
        )
        _register_chart_csv(sym, csv_p, fam, "P13_VI", priority=3)

    # 4. Phase 14 MM/HF/Hybrid survivors (optional)
    if isinstance(p14_sum, dict):
        raw_p14 = p14_sum.get("survivors", [])
        if not raw_p14 and isinstance(p14_sum.get("mm_survivors"), list):
            raw_p14 = p14_sum["mm_survivors"]
        if not raw_p14 and isinstance(p14_sum.get("hybrids"), list):
            raw_p14 = p14_sum["hybrids"]
        for s in raw_p14:
            if not isinstance(s, dict):
                continue
            sid = str(s.get("sleeve_id", ""))
            if not sid:
                continue
            sym = str(s.get("symbol", "BTCUSDT")).upper()
            tf = str(s.get("timeframe", "1H"))
            fam = str(s.get("family", ""))
            title_tr = _label_for_family(fam, family_labels)
            csv_p = _resolve_p14_csv(root, s)
            if csv_p is not None:
                st, monthly_r, _ = _compute_csv_stats_and_monthly(csv_p, disc_cut, val_end)
                _register_chart_csv(sym, csv_p, fam, "P14_MM", priority=2)
            else:
                sp = s.get("splits", {}) if isinstance(s.get("splits"), dict) else {}
                d_sp = sp.get("discovery", {}) if isinstance(sp.get("discovery"), dict) else {}
                v_sp = sp.get("virgin_val_2022_2023", {}) if isinstance(sp.get("virgin_val_2022_2023"), dict) else {}
                h_sp = sp.get("virgin_holdout_2024_2026", {}) if isinstance(sp.get("virgin_holdout_2024_2026"), dict) else {}
                disc_r = _finite_float(d_sp.get("net_r", s.get("disc_net_r_1x", 0.0)), 0.0, 2)
                val_r = _finite_float(v_sp.get("net_r", 0.0), 0.0, 2)
                hold_r = _finite_float(h_sp.get("net_r", 0.0), 0.0, 2)
                n_tr = int(s.get("full_n_trades", d_sp.get("n_trades", 0) + v_sp.get("n_trades", 0) + h_sp.get("n_trades", 0)))
                st = {
                    "disc_r": disc_r,
                    "val_r": val_r,
                    "hold_r": hold_r,
                    "oos_r": _finite_float(val_r + hold_r, 0.0, 2),
                    "pf": _finite_float(s.get("profit_factor", d_sp.get("profit_factor", 0.0)), 0.0, 2),
                    "wr": _finite_float(s.get("win_rate_pct", d_sp.get("win_rate", 0.0) * 100.0), 0.0, 1),
                    "n_trades": n_tr,
                }
                monthly_r = []
            dual = bool(s.get("dual_oos_positive", st["val_r"] > 0 and st["hold_r"] > 0))
            p14_rows.append(
                {
                    "sid": sid,
                    "sym": sym,
                    "tf": tf,
                    "fam": fam,
                    "title_tr": title_tr,
                    "grp": "Bakir Phase 14 MM/HF",
                    "w_pct": 0.0,
                    "health": "DUAL_OOS_OK" if dual else "OOS_FAIL",
                    "hazard": 0.0,
                    **st,
                    "dual_oos": dual,
                    "monthly_r": monthly_r,
                }
            )

    p12_rows.sort(key=lambda x: (-int(x["dual_oos"]), -x["oos_r"]))
    p13_rows.sort(key=lambda x: (-int(x["dual_oos"]), -x["oos_r"]))
    p14_rows.sort(key=lambda x: (-int(x["dual_oos"]), -x["oos_r"]))

    strategies = champs + shadows_top + p12_rows + p13_rows + p14_rows
    return strategies, chart_csv_sources


def _aggregate_ohlc_bars(
    open_ts_ns: np.ndarray,
    o: np.ndarray,
    h: np.ndarray,
    l: np.ndarray,
    c: np.ndarray,
    stride: int,
    include_time: bool,
    px_digits: int = 2,
) -> list[list[Any]]:
    n = len(open_ts_ns)
    if n == 0:
        return []
    bars: list[list[Any]] = []
    step = max(1, int(stride))
    for start in range(0, n, step):
        end = min(n, start + step)
        ts_str = _ns_to_ts(int(open_ts_ns[start]), include_time=include_time)
        o_v = _finite_float(o[start], 0.0, px_digits)
        h_v = _finite_float(np.nanmax(h[start:end]), o_v, px_digits)
        l_v = _finite_float(np.nanmin(l[start:end]), o_v, px_digits)
        c_v = _finite_float(c[end - 1], o_v, px_digits)
        bars.append([ts_str, o_v, h_v, l_v, c_v])
    return bars


def _collect_markers_for_window(
    sym: str,
    win_start_ns: int,
    win_end_ns: int,
    include_time: bool,
    fwd: dict[str, Any],
    csv_sources: list[dict[str, Any]],
    family_labels: dict[str, str],
    max_markers: int = 50,
    px_digits: int = 2,
) -> list[dict[str, Any]]:
    open_markers: list[dict[str, Any]] = []
    closed_candidates: list[tuple[int, int, dict[str, Any]]] = []
    seen_keys: set[tuple[Any, ...]] = set()

    # 1. Always include ALL open positions for this symbol
    for op in fwd.get("open_positions", []):
        if str(op.get("symbol", "")).upper() != sym:
            continue
        fam = str(op.get("family", ""))
        en_ts = _fmt_utc_str(op.get("entry_ts_utc"), include_time=include_time) or ""
        en_px = _finite_float(op.get("entry_price", 0.0), 0.0, px_digits)
        cur_px = _finite_float(op.get("current_price", 0.0), 0.0, px_digits)
        d_str = str(op.get("direction", "LONG")).upper()
        mk = {
            "entry_ts": en_ts,
            "exit_ts": None,
            "entry_px": en_px,
            "exit_px": cur_px,
            "sl": _opt_finite_float(op.get("stop_loss"), px_digits),
            "tp": _opt_finite_float(op.get("take_profit"), px_digits),
            "dir": d_str,
            "r": _finite_float(op.get("unrealized_r", 0.0), 0.0, 3),
            "reason": "OPEN_FORWARD",
            "fam": fam,
            "title_tr": _label_for_family(fam, family_labels),
            "role": str(op.get("role", "CHAMPION")),
            "is_open": True,
        }
        key = ("OPEN", en_ts, d_str, fam, round(en_px, 1))
        if key not in seen_keys:
            seen_keys.add(key)
            open_markers.append(mk)

    # 2. Recent closed paper trades from forward_paper_state.json inside window
    fwd_closed_added = 0
    fwd_closed_cap = 50 if include_time else 10
    for tr in fwd.get("recent_closed_trades", []):
        if fwd_closed_added >= fwd_closed_cap:
            break
        if str(tr.get("symbol", "")).upper() != sym:
            continue
        en_ns = _parse_utc_str_to_ns(tr.get("entry_ts_utc"))
        ex_ns = _parse_utc_str_to_ns(tr.get("exit_ts_utc"))
        if en_ns is None or ex_ns is None:
            continue
        if en_ns < win_start_ns or en_ns > win_end_ns:
            continue
        fam = str(tr.get("family", ""))
        d_str = str(tr.get("direction", "LONG")).upper()
        en_ts = _ns_to_ts(en_ns, include_time=include_time)
        ex_ts = _ns_to_ts(ex_ns, include_time=include_time)
        en_px = _finite_float(tr.get("entry_price", 0.0), 0.0, px_digits)
        ex_px = _finite_float(tr.get("exit_price", 0.0), 0.0, px_digits)
        key = (en_ts, ex_ts, d_str, fam, round(en_px, 1))
        if key in seen_keys:
            continue
        seen_keys.add(key)
        fwd_closed_added += 1
        mk = {
            "entry_ts": en_ts,
            "exit_ts": ex_ts,
            "entry_px": en_px,
            "exit_px": ex_px,
            "sl": _opt_finite_float(tr.get("stop_loss"), px_digits),
            "tp": _opt_finite_float(tr.get("take_profit"), px_digits),
            "dir": d_str,
            "r": _finite_float(tr.get("realized_r", 0.0), 0.0, 3),
            "reason": str(tr.get("exit_reason", "CLOSED")),
            "fam": fam,
            "title_tr": _label_for_family(fam, family_labels),
            "role": str(tr.get("role", "CHAMPION")),
            "is_open": False,
        }
        closed_candidates.append((0, -ex_ns, mk))

    # 3. Closed trades from Exact Decimal CSVs inside window (prioritize Champions, P14, P13, P12, Challengers)
    sorted_sources = sorted(csv_sources, key=lambda x: x["priority"])
    csv_candidates: list[tuple[int, int, dict[str, Any]]] = []
    per_sleeve_cap = 12 if include_time else 10
    for src in sorted_sources:
        csv_p: Path = src["csv_p"]
        try:
            df = pd.read_csv(
                csv_p,
                usecols=[
                    "direction",
                    "entry_ts_ns",
                    "exit_ts_ns",
                    "entry_price",
                    "exit_price",
                    "initial_sl",
                    "realized_r",
                    "exit_reason",
                ],
            )
        except Exception:
            continue
        if df.empty:
            continue
        en_arr = df["entry_ts_ns"].to_numpy(np.int64)
        ov = np.flatnonzero((en_arr >= win_start_ns) & (en_arr <= win_end_ns))
        if ov.size == 0:
            continue
        if ov.size > per_sleeve_cap:
            pick = ov[np.linspace(0, ov.size - 1, per_sleeve_cap, dtype=np.int64)]
        else:
            pick = ov
        fam = str(src["fam"])
        role = str(src["role"])
        prio = int(src["priority"])
        title_tr = _label_for_family(fam, family_labels)
        for i in pick:
            row = df.iloc[int(i)]
            en_ns = int(row["entry_ts_ns"])
            ex_ns = int(row["exit_ts_ns"])
            d_str = "LONG" if int(row["direction"]) > 0 else "SHORT"
            en_ts = _ns_to_ts(en_ns, include_time=include_time)
            ex_ts = _ns_to_ts(ex_ns, include_time=include_time)
            en_px = _finite_float(row["entry_price"], 0.0, px_digits)
            ex_px = _finite_float(row["exit_price"], 0.0, px_digits)
            key = (en_ts, ex_ts, d_str, fam, round(en_px, 1))
            if key in seen_keys:
                continue
            seen_keys.add(key)
            mk = {
                "entry_ts": en_ts,
                "exit_ts": ex_ts,
                "entry_px": en_px,
                "exit_px": ex_px,
                "sl": _opt_finite_float(row["initial_sl"], px_digits),
                "tp": None,
                "dir": d_str,
                "r": _finite_float(row["realized_r"], 0.0, 3),
                "reason": str(row["exit_reason"]),
                "fam": fam,
                "title_tr": title_tr,
                "role": role,
                "is_open": False,
            }
            csv_candidates.append((prio, en_ns, mk))

    rem = max(0, max_markers - len(open_markers))
    chosen_fwd = [item[2] for item in sorted(closed_candidates, key=lambda x: x[1])[:rem]]
    rem_csv = max(0, rem - len(chosen_fwd))
    chosen_csv: list[dict[str, Any]] = []
    if rem_csv > 0 and csv_candidates:
        if include_time:
            # H4: newest first within highest priority sleeves
            csv_candidates.sort(key=lambda item: (item[0], -item[1]))
            chosen_csv = [item[2] for item in csv_candidates[:rem_csv]]
        else:
            # D1: take priority-ranked pool first (at least 2x rem_csv if available), then spread evenly by date
            csv_candidates.sort(key=lambda item: (item[0], item[1]))
            # Keep balanced mix from best priority tiers (e.g. Champions + P14 + P13 + P12)
            best_prio = csv_candidates[0][0]
            tier_pool = [item for item in csv_candidates if item[0] <= max(best_prio + 2, 3)]
            if len(tier_pool) < rem_csv:
                tier_pool = csv_candidates
            tier_pool.sort(key=lambda item: item[1])
            if len(tier_pool) > rem_csv:
                idx = np.linspace(0, len(tier_pool) - 1, rem_csv, dtype=np.int64)
                chosen_csv = [tier_pool[int(i)][2] for i in idx]
            else:
                chosen_csv = [item[2] for item in tier_pool]

    chosen_closed = chosen_fwd + chosen_csv
    # Sort closed chronologically for clean chart rendering, open positions at the end
    chosen_closed.sort(key=lambda m: m["entry_ts"])
    open_markers.sort(key=lambda m: m["entry_ts"])
    return chosen_closed + open_markers


def _build_price_charts(
    fwd: dict[str, Any],
    chart_csv_sources: dict[str, list[dict[str, Any]]],
    family_labels: dict[str, str],
    h4_count: int = 240,
    d1_target_bars: int = 440,
    max_markers: int = 50,
    px_digits: int = 2,
) -> dict[str, dict[str, Any]]:
    cut_2022_ns = int(pd.Timestamp("2022-01-01", tz="UTC").value)
    out: dict[str, dict[str, Any]] = {}

    for sym, pq_path in SEALED_PRICE_SOURCES.items():
        if not pq_path.exists():
            continue
        df = pd.read_parquet(pq_path, columns=["ts_ns", "open", "high", "low", "close", "volume"])
        ts_ns = df["ts_ns"].to_numpy(np.int64)
        o = df["open"].to_numpy(np.float64)
        h = df["high"].to_numpy(np.float64)
        l = df["low"].to_numpy(np.float64)
        c = df["close"].to_numpy(np.float64)
        v = df["volume"].to_numpy(np.float64)

        # Ensure strictly ascending timestamps
        if ts_ns.size > 1 and np.any(ts_ns[1:] < ts_ns[:-1]):
            order = np.argsort(ts_ns, kind="mergesort")
            ts_ns, o, h, l, c, v = ts_ns[order], o[order], h[order], l[order], c[order], v[order]

        # H4: slice tail ~120 days first for fast XAUUSD M1 resampling
        h4_tail_cut = int(ts_ns[-1]) - 90 * NS_PER_DAY
        i0 = int(np.searchsorted(ts_ns, h4_tail_cut, side="left"))
        b_h4 = resample_from_m1(ts_ns[i0:], o[i0:], h[i0:], l[i0:], c[i0:], v[i0:], "4H")
        s_h4 = max(0, len(b_h4) - h4_count)
        h4_bars = _aggregate_ohlc_bars(
            b_h4.open_ts_ns[s_h4:],
            b_h4.open[s_h4:],
            b_h4.high[s_h4:],
            b_h4.low[s_h4:],
            b_h4.close[s_h4:],
            stride=1,
            include_time=True,
            px_digits=px_digits,
        )
        h4_win_start = int(b_h4.open_ts_ns[s_h4]) if len(b_h4) > 0 else 0
        h4_win_end = int(b_h4.close_ts_ns[-1]) if len(b_h4) > 0 else 0
        h4_markers = _collect_markers_for_window(
            sym=sym,
            win_start_ns=h4_win_start,
            win_end_ns=h4_win_end,
            include_time=True,
            fwd=fwd,
            csv_sources=chart_csv_sources.get(sym, []),
            family_labels=family_labels,
            max_markers=max_markers,
            px_digits=px_digits,
        )

        # D1: 2022-01-01 .. latest (aggregated into <= d1_target_bars true OHLC candles)
        d0 = int(np.searchsorted(ts_ns, cut_2022_ns, side="left"))
        b_d1 = resample_from_m1(ts_ns[d0:], o[d0:], h[d0:], l[d0:], c[d0:], v[d0:], "1D")
        d1_stride = max(1, math.ceil(len(b_d1) / d1_target_bars)) if len(b_d1) > d1_target_bars else 1
        d1_bars = _aggregate_ohlc_bars(
            b_d1.open_ts_ns,
            b_d1.open,
            b_d1.high,
            b_d1.low,
            b_d1.close,
            stride=d1_stride,
            include_time=False,
            px_digits=px_digits,
        )
        d1_win_start = int(b_d1.open_ts_ns[0]) if len(b_d1) > 0 else cut_2022_ns
        d1_win_end = int(b_d1.close_ts_ns[-1]) if len(b_d1) > 0 else 0
        d1_markers = _collect_markers_for_window(
            sym=sym,
            win_start_ns=d1_win_start,
            win_end_ns=d1_win_end,
            include_time=False,
            fwd=fwd,
            csv_sources=chart_csv_sources.get(sym, []),
            family_labels=family_labels,
            max_markers=max_markers,
            px_digits=px_digits,
        )

        out[sym] = {
            "h4": {
                "bars": h4_bars,
                "markers": h4_markers,
                "stride_days": None,
                "bars_end_ts": h4_bars[-1][0] if h4_bars else None,
            },
            "d1": {
                "bars": d1_bars,
                "markers": d1_markers,
                "stride_days": int(d1_stride),
                "bars_end_ts": d1_bars[-1][0] if d1_bars else None,
            },
        }
    return out


def _trim_forward(fwd: dict[str, Any]) -> dict[str, Any]:
    open_out = []
    for op in fwd.get("open_positions", []):
        open_out.append(
            {
                "sleeve_id": op.get("sleeve_id"),
                "role": op.get("role"),
                "symbol": op.get("symbol"),
                "asset_class": op.get("asset_class"),
                "timeframe": op.get("timeframe"),
                "family": op.get("family"),
                "direction": op.get("direction"),
                "entry_ts_utc": op.get("entry_ts_utc"),
                "current_bar_utc": op.get("current_bar_utc"),
                "entry_price": _finite_float(op.get("entry_price", 0.0), 0.0, 2),
                "current_price": _finite_float(op.get("current_price", 0.0), 0.0, 2),
                "stop_loss": _opt_finite_float(op.get("stop_loss"), 2),
                "take_profit": _opt_finite_float(op.get("take_profit"), 2),
                "risk_usd_base": _finite_float(op.get("risk_usd_base", 0.0), 0.0, 2),
                "units": _finite_float(op.get("units", 0.0), 0.0, 4),
                "dynamic_weight_pct": _finite_float(op.get("dynamic_weight_pct", 0.0), 0.0, 2),
                "unrealized_r": _finite_float(op.get("unrealized_r", 0.0), 0.0, 3),
                "unrealized_pnl_usd_base": _finite_float(op.get("unrealized_pnl_usd_base", 0.0), 0.0, 2),
                "hold_bars": int(op.get("hold_bars", 0)),
                "be_moved": bool(op.get("be_moved", False)),
                "trail_moved": bool(op.get("trail_moved", False)),
                "status": op.get("status", "OPEN_FORWARD"),
            }
        )

    cards_out = []
    for c in fwd.get("signal_cards", []):
        cards_out.append(
            {
                "sleeve_id": c.get("sleeve_id"),
                "role": c.get("role"),
                "symbol": c.get("symbol"),
                "asset_class": c.get("asset_class"),
                "timeframe": c.get("timeframe"),
                "family": c.get("family"),
                "bar_ts_utc": c.get("bar_ts_utc"),
                "action": c.get("action"),
                "entry_ref_price": _finite_float(c.get("entry_ref_price", 0.0), 0.0, 2),
                "stop_loss_price": _opt_finite_float(c.get("stop_loss_price"), 2),
                "take_profit_price": _opt_finite_float(c.get("take_profit_price"), 2),
                "dynamic_weight_pct": _finite_float(c.get("dynamic_weight_pct", 0.0), 0.0, 2),
                "dynamic_risk_usd": _finite_float(c.get("dynamic_risk_usd", 0.0), 0.0, 2),
                "last_signal_action": c.get("last_signal_action"),
                "last_signal_ts_utc": c.get("last_signal_ts_utc"),
                "health_status": c.get("health_status"),
                "decay_hazard": _finite_float(c.get("decay_hazard", 0.0), 0.0, 3),
            }
        )

    closed_out = []
    for t in fwd.get("recent_closed_trades", [])[:40]:
        closed_out.append(
            {
                "sleeve_id": t.get("sleeve_id"),
                "role": t.get("role"),
                "symbol": t.get("symbol"),
                "timeframe": t.get("timeframe"),
                "family": t.get("family"),
                "direction": t.get("direction"),
                "entry_ts_utc": t.get("entry_ts_utc"),
                "exit_ts_utc": t.get("exit_ts_utc"),
                "entry_price": _finite_float(t.get("entry_price", 0.0), 0.0, 2),
                "exit_price": _finite_float(t.get("exit_price", 0.0), 0.0, 2),
                "stop_loss": _opt_finite_float(t.get("stop_loss"), 2),
                "take_profit": _opt_finite_float(t.get("take_profit"), 2),
                "realized_r": _finite_float(t.get("realized_r", 0.0), 0.0, 3),
                "risk_usd_base": _finite_float(t.get("risk_usd_base", 0.0), 0.0, 2),
                "net_pnl_usd_base": _finite_float(t.get("net_pnl_usd_base", 0.0), 0.0, 2),
                "exit_reason": t.get("exit_reason"),
                "hold_bars": int(t.get("hold_bars", 0)),
            }
        )

    return {
        "generated_utc": fwd.get("generated_utc"),
        "capital_usd": _finite_float(fwd.get("capital_usd", 100000.0), 100000.0, 2),
        "base_risk_pct": _finite_float(fwd.get("base_risk_pct", 0.01), 0.01, 4),
        "latest_bar_ts_by_symbol": fwd.get("latest_bar_ts_by_symbol", {}),
        "portfolio_state": fwd.get("portfolio_state", {}),
        "governance_card": fwd.get("governance_card", {}),
        "open_positions": open_out,
        "signal_cards": cards_out,
        "recent_closed_trades": closed_out,
    }


def _compact_phase_summary(p_sum: dict[str, Any] | None) -> dict[str, Any] | None:
    if not isinstance(p_sum, dict):
        return None
    surv = p_sum.get("survivors", [])
    if not isinstance(surv, list):
        surv = []
    out: dict[str, Any] = {
        "campaign_id": p_sum.get("campaign_id"),
        "cumulative_trials_total": int(p_sum.get("cumulative_trials_total", p_sum.get("cumulative_trials", 0))),
        "stage_counts": p_sum.get("stage_counts", {}),
        "dual_oos_positive_count": int(
            p_sum.get(
                "dual_oos_positive_count",
                sum(1 for s in surv if isinstance(s, dict) and s.get("dual_oos_positive")),
            )
        ),
        "n_survivors": len(surv),
        "families": p_sum.get("families", []),
    }
    if "hybrids" in p_sum and isinstance(p_sum["hybrids"], list):
        out["n_hybrids"] = len(p_sum["hybrids"])
    if "elapsed_sec" in p_sum:
        out["elapsed_sec"] = _finite_float(p_sum.get("elapsed_sec", 0.0), 0.0, 2)
    return out


def _encode_bundle(bundle: dict[str, Any]) -> bytes:
    clean = _sanitize_json(bundle)
    raw = json.dumps(clean, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    return raw.encode("utf-8")


def export_bundle(root: Path = ROOT, out_path: Path = OUT_PATH) -> tuple[Path, int, dict[str, Any]]:
    p12_sum = _read_json(root / "deliverables" / "phase12" / "phase12_validation_summary.json", {})
    p13_sum = _read_json(root / "deliverables" / "phase13" / "vol_intel_virgin_summary.json", {})
    p14_path = root / "deliverables" / "phase14" / "mm_swarm_summary.json"
    p14_sum = _read_json(p14_path, None) if p14_path.exists() else None
    reg = _read_json(root / "deliverables" / "phase11" / "champion_challenger_registry.json", {})
    fwd = _read_json(root / "deliverables" / "paper_forward" / "forward_paper_state.json", {})

    if isinstance(p14_sum, dict):
        cum_trials = int(
            p14_sum.get(
                "cumulative_trials_total",
                p14_sum.get(
                    "cumulative_trials",
                    p13_sum.get("cumulative_trials_total", p12_sum.get("cumulative_trials_total", 0)),
                ),
            )
        )
    else:
        cum_trials = int(
            p13_sum.get("cumulative_trials_total", p12_sum.get("cumulative_trials_total", 0))
        )

    family_labels = dict(BASE_FAMILY_LABELS)
    portfolio_monthly, mc_pools = _build_portfolio_monthly_and_mc(root, p12_sum)
    strategies, chart_csv_sources = _collect_strategies_and_csv_index(
        root=root,
        reg=reg,
        p12_sum=p12_sum,
        p13_sum=p13_sum,
        p14_sum=p14_sum,
        family_labels=family_labels,
    )

    # Start with high-detail charts & trim only if bundle exceeds MAX_BUNDLE_BYTES
    profiles = [
        {"d1_target_bars": 460, "max_markers": 50, "monthly_digits": 3, "px_digits": 2},
        {"d1_target_bars": 360, "max_markers": 40, "monthly_digits": 2, "px_digits": 2},
        {"d1_target_bars": 280, "max_markers": 30, "monthly_digits": 2, "px_digits": 1},
    ]

    p12_b = p12_sum.get("part_b_benchmark", {})
    funnel_hist = reg.get("discovery_funnel_history") or []
    funnel_last = funnel_hist[-1] if funnel_hist else {}
    renewal = {
        "thresholds": {
            "decay_hazard_trigger": 0.80,
            "champion_t126_sharpe_floor": 0.0,
            "challenger_t63_sharpe_min": 0.50,
            "challenger_max_corr": 0.28,
            "cost_1_5x_positive": True,
            "purge_embargo_days": 5,
            "human_approval_required": True,
        },
        "regime_labels_tr": REGIME_LABELS_TR,
        "last_daily_regime": reg.get("last_daily_regime", {}),
        "funnel_stages": funnel_last,
        "pending_proposals": reg.get("PENDING_PROMOTION_PROPOSALS", []),
        "n_champions": len(reg.get("ACTIVE_CHAMPIONS", {})),
        "n_challengers": len(reg.get("SHADOW_CHALLENGERS", {})),
        "n_retired": len(reg.get("RETIRED_ARCHIVE", {})),
        "phase13_summary": _compact_phase_summary(p13_sum),
        "phase14_summary": _compact_phase_summary(p14_sum),
    }

    fwd_trimmed = _trim_forward(fwd)
    generated_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    encoded = b""
    bundle: dict[str, Any] = {}
    chosen_profile = profiles[0]
    for prof in profiles:
        chosen_profile = prof
        if prof["monthly_digits"] < 3:
            for st_row in strategies:
                st_row["monthly_r"] = [
                    [m[0], round(float(m[1]), prof["monthly_digits"]), int(m[2])]
                    for m in st_row["monthly_r"]
                ]
        price_charts = _build_price_charts(
            fwd=fwd,
            chart_csv_sources=chart_csv_sources,
            family_labels=family_labels,
            h4_count=240,
            d1_target_bars=prof["d1_target_bars"],
            max_markers=prof["max_markers"],
            px_digits=prof["px_digits"],
        )
        bundle = {
            "generated_utc": generated_utc,
            "mode": "PAPER_ONLY",
            "allow_live_orders": False,
            "autonomous_live_mutation_allowed": False,
            "cumulative_trials": cum_trials,
            "family_labels": family_labels,
            "portfolio_monthly": portfolio_monthly,
            "p12_comparison": p12_b.get("comparison_table", {}),
            "p12_five_edges": p12_b.get("five_edges_scorecard", {}),
            "p12_gates": p12_b.get("gates", {}),
            "p12_fresh_audit": p12_b.get("fresh_account_audit", {}),
            "strategies": strategies,
            "price_charts": price_charts,
            "forward": fwd_trimmed,
            "renewal": renewal,
            "mc_pools": mc_pools,
        }
        encoded = _encode_bundle(bundle)
        if len(encoded) < MAX_BUNDLE_BYTES:
            break

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(encoded)

    stats = {
        "bytes": len(encoded),
        "kb": round(len(encoded) / 1024.0, 2),
        "profile": chosen_profile,
        "phase14_present": bool(p14_sum is not None),
        "n_months": len(portfolio_monthly),
        "n_strategies": len(strategies),
        "n_families": len(family_labels),
        "n_open_positions": len(fwd_trimmed["open_positions"]),
        "chart_summary": {
            sym: {
                "h4_bars": len(ch["h4"]["bars"]),
                "h4_markers": len(ch["h4"]["markers"]),
                "h4_open_markers": sum(1 for m in ch["h4"]["markers"] if m["is_open"]),
                "h4_end": ch["h4"]["bars_end_ts"],
                "d1_bars": len(ch["d1"]["bars"]),
                "d1_stride": ch["d1"]["stride_days"],
                "d1_markers": len(ch["d1"]["markers"]),
                "d1_open_markers": sum(1 for m in ch["d1"]["markers"] if m["is_open"]),
                "d1_end": ch["d1"]["bars_end_ts"],
            }
            for sym, ch in bundle["price_charts"].items()
        },
        "mc_pool_sizes": {k: len(v) for k, v in mc_pools.items()},
    }
    return out_path, len(encoded), stats


def main() -> None:
    out_path, n_bytes, stats = export_bundle(ROOT, OUT_PATH)
    # Strict round-trip validation rejecting NaN/Infinity tokens
    raw = out_path.read_text(encoding="utf-8")

    def _reject_const(token: str) -> None:
        raise ValueError(f"Forbidden non-finite JSON token detected: {token}")

    parsed = json.loads(raw, parse_constant=_reject_const)
    assert parsed["mode"] == "PAPER_ONLY"
    assert parsed["allow_live_orders"] is False
    assert parsed["autonomous_live_mutation_allowed"] is False
    assert n_bytes < MAX_BUNDLE_BYTES, f"Bundle too large: {n_bytes} >= {MAX_BUNDLE_BYTES}"

    print(f"Exported {out_path} ({stats['kb']} KB / {n_bytes} bytes)")
    print(json.dumps(stats, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
