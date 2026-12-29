"""TradingView Pine Script v5 Exporter for Project XAU StrategyGenomes.

Enforces strict non-repainting semantics:
  - `request.security(..., barmerge.lookahead_off)` strictly on `[1]` closed HTF bars!
  - Full `input.*` settings matching the genome's configurable parameters
  - DST-accurate session strings using IANA timezone names (Europe/London, America/New_York, Asia/Tokyo)
  - 1% risk position sizing, SL/TP, break-even, trailing stop, and time exit
"""

from __future__ import annotations

from typing import Any

from xau_factory.genome.schema import StrategyGenome


_SESSION_MAP = {
    "LONDON": ('"0800-1700"', '"Europe/London"'),
    "NY": ('"0800-1700"', '"America/New_York"'),
    "LONDON_NY_OVERLAP": ('"0800-1200"', '"America/New_York"'),
    "ASIA": ('"0900-1800"', '"Asia/Tokyo"'),
    "ASIA_LONDON_OVERLAP": ('"0800-1000"', '"Europe/London"'),
    "LONDON_OPEN_2H": ('"0800-1000"', '"Europe/London"'),
    "NY_OPEN_2H": ('"0800-1000"', '"America/New_York"'),
    "LIQUID_LONDON_NY": ('"0800-2100"', '"Europe/London"'),
    "ALL_NON_ROLLOVER": ('"2300-2100"', '"UTC"'),
    "ALL_HOURS": ('"0000-2359"', '"UTC"'),
}

_TF_MAP = {
    "1m": "1", "2m": "2", "3m": "3", "4m": "4", "5m": "5", "6m": "6", "7m": "7",
    "8m": "8", "9m": "9", "10m": "10", "11m": "11", "12m": "12",
    "15m": "15", "20m": "20", "25m": "25", "30m": "30", "45m": "45",
    "1H": "60", "2H": "120", "3H": "180", "4H": "240", "6H": "360",
    "8H": "480", "12H": "720", "1D": "D",
}


def export_to_pinescript_v5(genome: StrategyGenome, status_label: str = "RESEARCH_ONLY") -> str:
    """Export a StrategyGenome into compilable, non-repainting TradingView Pine Script v5."""
    gid = genome.genome_id or genome.compute_hash()
    fam = genome.entry_model.get("family", "ema_cross")
    thresh = float(genome.entry_model.get("threshold", 1.2))
    formula_comment = str(genome.entry_model.get("formula", fam))
    entry_tf = genome.timeframe.get("entry_tf", "1H")
    regime_tf = genome.timeframe.get("regime_tf", "4H")
    sess_key = genome.session_filter.get("session", "ALL_NON_ROLLOVER")
    sess_hours, sess_tz = _SESSION_MAP.get(sess_key, ('"2300-2100"', '"UTC"'))
    sl_model = genome.stop_loss_model.get("model", "atr")
    sl_param = float(genome.stop_loss_model.get("param", 1.5))
    sl_lb = int(genome.stop_loss_model.get("lookback", 14))
    tp_on = bool(genome.take_profit_model.get("enabled", True))
    tp_r = float(genome.take_profit_model.get("tp_r", 2.0))
    em = genome.exit_model
    be_on = bool(em.get("be_enabled", False))
    be_tr = max(float(em.get("be_trigger_r", 1.2)), 0.5)
    trail_on = bool(em.get("trail_enabled", False))
    trail_m = max(float(em.get("trail_mult", 2.5)), 0.5)
    time_on = bool(em.get("time_enabled", False))
    max_hold = max(int(em.get("max_hold_bars", 48)), 1)
    allow_l = bool(genome.long_conditions.get("enabled", True))
    allow_s = bool(genome.short_conditions.get("enabled", True))
    risk_pct = float(genome.risk_management.get("risk_pct", 0.01)) * 100.0

    lb_raw = genome.entry_model.get("lookback")
    lb_custom = int(lb_raw) if lb_raw is not None else None

    # Generate Pine entry expression block
    if fam == "ema_cross":
        if lb_custom is not None:
            fast_len = max(5, lb_custom // 3)
            slow_len = lb_custom
        else:
            fast_len = 12
            slow_len = 50
        sig_block = f"""emaFast = ta.ema(close, {fast_len})
emaSlow = ta.ema(close, {slow_len})
longSig  = ta.crossover(emaFast, emaSlow)
shortSig = ta.crossunder(emaFast, emaSlow)"""
    elif fam == "macd_mom":
        sig_block = """[macdLine, sigLine, _] = ta.macd(close, 12, 26, 9)
longSig  = ta.crossover(macdLine, sigLine)
shortSig = ta.crossunder(macdLine, sigLine)"""
    elif fam == "donchian_breakout" or fam == "donchian_40" or fam == "hurst_breakout":
        if fam == "donchian_breakout" and lb_custom is not None:
            lb = lb_custom
        else:
            lb = 40 if fam == "donchian_40" else 20
        sig_block = f"""hh = ta.highest(high[1], {lb})
ll = ta.lowest(low[1], {lb})
longSig  = close > hh
shortSig = close < ll"""
    elif fam == "zscore_mr":
        lb_z = lb_custom if lb_custom is not None else 20
        z_th = float(genome.entry_model.get("threshold", genome.entry_model.get("z_thresh", 2.0)))
        sig_block = f"""muZ = ta.sma(close, {lb_z})
sdZ = ta.stdev(close, {lb_z}, biased=true)
zVal = sdZ > 1e-12 ? (close - muZ) / sdZ : 0.0
longSig  = zVal < -{z_th:.2f}
shortSig = zVal > {z_th:.2f}"""
    elif fam == "rsi_reversion":
        ob = min(82.0, 62.0 + thresh * 6.0)
        os_ = max(18.0, 38.0 - thresh * 6.0)
        sig_block = f"""rsiVal = ta.rsi(close, 14)
longSig  = rsiVal < {os_:.1f}
shortSig = rsiVal > {ob:.1f}"""
    elif fam == "bb_reversion":
        sig_block = """[bbMid, bbUp, bbDn] = ta.bb(close, 20, 2.0)
longSig  = close < bbDn
shortSig = close > bbUp"""
    elif fam == "ichimoku_trend":
        sig_block = """tenkan   = 0.5 * (ta.highest(high, 9) + ta.lowest(low, 9))
kijun    = 0.5 * (ta.highest(high, 26) + ta.lowest(low, 26))
spanARaw = 0.5 * (tenkan + kijun)
spanBRaw = 0.5 * (ta.highest(high, 52) + ta.lowest(low, 52))
spanA    = spanARaw[26]
spanB    = spanBRaw[26]
cloudTop = math.max(spanA, spanB)
cloudBot = math.min(spanA, spanB)
longSig  = ta.crossover(tenkan, kijun) and close > cloudTop
shortSig = ta.crossunder(tenkan, kijun) and close < cloudBot"""
    elif fam == "psar_trend":
        sig_block = """psar = ta.sar(0.02, 0.02, 0.2)
longSig  = ta.crossover(close, psar)
shortSig = ta.crossunder(close, psar)"""
    elif fam == "volatility_squeeze_breakout":
        sig_block = """[bbMidS, bbUpS, bbDnS] = ta.bb(close, 20, 2.0)
kcMidS = ta.ema(close, 20)
kcAtrS = ta.atr(20)
inSqueeze = (bbUpS < kcMidS + 1.5 * kcAtrS) and (bbDnS > kcMidS - 1.5 * kcAtrS)
wasSqueeze = ta.barssince(inSqueeze[1]) <= 5
longSig  = wasSqueeze and close > bbUpS
shortSig = wasSqueeze and close < bbDnS"""
    elif fam == "liquidity_sweep_reversal":
        sig_block = """priorHi = ta.highest(high[1], 20)
priorLo = ta.lowest(low[1], 20)
longSig  = low < priorLo and close > priorLo
shortSig = high > priorHi and close < priorHi"""
    elif fam == "vol_adjusted_carry_momentum":
        sig_block = f"""sigV = math.max(ta.stdev(math.log(close / close[1]), 24), 1e-6)
m8  = math.log(close / close[8])  / (sigV * math.sqrt(8))
m24 = math.log(close / close[24]) / (sigV * math.sqrt(24))
m64 = math.log(close / close[64]) / (sigV * math.sqrt(64))
mComp = 0.25 * m8 + 0.35 * m24 + 0.40 * m64
longSig  = ta.crossover(mComp, {thresh:.2f})
shortSig = ta.crossunder(mComp, -{thresh:.2f})"""
    elif fam == "cross_horizon_tsmom_volscale":
        sig_block = f"""sigT = math.max(ta.stdev(math.log(close / close[1]), 40), 1e-6)
t20  = math.log(close / close[20])  / (sigT * math.sqrt(20))
t60  = math.log(close / close[60])  / (sigT * math.sqrt(60))
t120 = math.log(close / close[120]) / (sigT * math.sqrt(120))
tsComp = 0.25 * math.tanh(0.45 * t20) + 0.35 * math.tanh(0.45 * t60) + 0.40 * math.tanh(0.45 * t120)
longSig  = ta.crossover(tsComp, {max(0.20, 0.45 * thresh):.2f}) and t60 > 0.15
shortSig = ta.crossunder(tsComp, -{max(0.20, 0.45 * thresh):.2f}) and t60 < -0.15"""
    elif fam == "vix_expansion_crisis_trend":
        sig_block = f"""hhV = ta.highest(high[1], 14)
llV = ta.lowest(low[1], 14)
atrV = ta.atr(14)
volExp = atrV > ta.sma(atrV, 60) * {1.0 + 0.22 * thresh:.2f}
bodyOk = math.abs(close - open) / math.max(high - low, 1e-6) >= 0.45
longSig  = volExp and bodyOk and close > hhV
shortSig = volExp and bodyOk and close < llV"""
    elif fam == "short_bias_breakdown_momentum":
        sig_block = """hhUp = ta.highest(high[1], 24)
llDn = ta.lowest(low[1], 12)
efB = ta.ema(close, 12)
esB = ta.ema(close, 40)
atrOk = ta.atr(14) >= ta.sma(ta.atr(14), 48) * 0.98
longSig  = close > hhUp and efB > esB and close > esB
shortSig = close < llDn and efB < esB and atrOk"""
    elif fam == "dual_timeframe_macro_pullback":
        sig_block = """e50P = ta.ema(close, 50)
e200P = ta.ema(close, 200)
[_, _, adxP] = ta.dmi(14, 14)
rsiP = ta.rsi(close, 14)
longSig  = e50P > e200P and adxP >= 18.0 and ta.crossover(rsiP, 42.0) and close > e200P
shortSig = e50P < e200P and adxP >= 18.0 and ta.crossunder(rsiP, 58.0) and close < e200P"""
    elif fam == "forced_liquidation_cascade_reversal":
        sig_block = f"""hhLiq = ta.highest(high[1], 20)
llLiq = ta.lowest(low[1], 20)
lrLiq = math.abs(math.log(math.max(close, 1e-6) / math.max(close[1], 1e-6)))
kyleRaw = lrLiq / math.max(volume, 1.0)
kyleZ = (kyleRaw - ta.sma(kyleRaw, 64)) / math.max(ta.stdev(kyleRaw, 64), 1e-9)
rngLiq = math.max(high - low, 1e-9)
clvLiq = (close - low) / rngLiq
liqThr = {0.65 * thresh:.2f}
longSig  = low < llLiq and close > llLiq and clvLiq >= 0.45 and kyleZ >= liqThr
shortSig = high > hhLiq and close < hhLiq and clvLiq <= 0.55 and kyleZ >= liqThr"""
    elif fam == "dealer_gamma_pin_exhaustion":
        sig_block = f"""atrG = ta.atr(14)
atrGm = ta.sma(atrG, 60)
stepG = math.pow(10.0, math.floor(math.log10(math.max(close[1], 1e-6)) - 1.0))
strikeG = math.round(close[1] / stepG) * stepG
devAtrG = (close - strikeG) / math.max(atrG, 1e-9)
distFracG = math.abs(close - strikeG) / math.max(stepG, 1e-9)
pinOk = distFracG <= 0.45 and atrG <= atrGm * 1.05
escOk = atrG >= atrGm * {1.15 * max(0.2, thresh):.2f} and math.abs(close - strikeG) > math.abs(close[1] - strikeG)
longSig  = (escOk and devAtrG >= {1.2 * thresh:.2f} and close > close[1]) or (pinOk and devAtrG <= {-0.35 * thresh:.2f})
shortSig = (escOk and devAtrG <= {-1.2 * thresh:.2f} and close < close[1]) or (pinOk and devAtrG >= {0.35 * thresh:.2f})"""
    elif fam == "crowded_algo_herding_contrarian":
        sync_th = min(0.95, max(0.40, 0.65 + 0.15 * thresh))
        sig_block = f"""vEmaH = ta.ema(close, 12) > ta.ema(close, 50) ? 1.0 : -1.0
rH = ta.rsi(close, 14)
vRsiH = rH > 60.0 ? 1.0 : (rH < 40.0 ? -1.0 : 0.0)
[_, _, mHistH] = ta.macd(close, 12, 26, 9)
vMacdH = mHistH > 0.0 ? 1.0 : (mHistH < 0.0 ? -1.0 : 0.0)
vDonH = close > ta.highest(high[1], 20) ? 1.0 : (close < ta.lowest(low[1], 20) ? -1.0 : 0.0)
[_, bbUpH, bbDnH] = ta.bb(close, 20, 2.0)
vBbH = close > bbUpH ? 1.0 : (close < bbDnH ? -1.0 : 0.0)
syncH = (vEmaH + vRsiH + vMacdH + vDonH + vBbH) / 5.0
rngH = math.max(high - low, 1e-9)
clvH = (close - low) / rngH
elevH = rngH >= 0.9 * ta.atr(14)
longSig  = elevH and syncH <= -{sync_th:.2f} and clvH >= 0.45
shortSig = elevH and syncH >= {sync_th:.2f} and clvH <= 0.55"""
    elif fam == "flow_toxicity_vpin_absorption":
        sig_block = f"""atrVpin = math.max(ta.atr(14), 1e-9)
rngVpin = math.max(high - low, 1e-9)
clvVpin = (close - low) / rngVpin
bodyVpin = close - open
dispVpin = math.abs(bodyVpin) / atrVpin
volZ = (volume - ta.sma(volume, 48)) / math.max(ta.stdev(volume, 48), 1e-9)
vBuy = volume * (0.5 + 0.5 * ((2.0 * close - high - low) / rngVpin))
vImb = math.abs(2.0 * vBuy - volume) / math.max(volume, 1e-9)
vpinRaw = ta.sma(vImb, 32)
vpinZ = (vpinRaw - ta.sma(vpinRaw, 64)) / math.max(ta.stdev(vpinRaw, 64), 1e-9)
absLong  = volZ >= {0.65 * thresh:.2f} and dispVpin <= 0.45 and rngVpin >= 0.60 * atrVpin and clvVpin >= 0.58
absShort = volZ >= {0.65 * thresh:.2f} and dispVpin <= 0.45 and rngVpin >= 0.60 * atrVpin and clvVpin <= 0.42
brkLong  = vpinZ >= {0.80 * thresh:.2f} and dispVpin >= {0.85 * thresh:.2f} and bodyVpin > 0 and clvVpin >= 0.60
brkShort = vpinZ >= {0.80 * thresh:.2f} and dispVpin >= {0.85 * thresh:.2f} and bodyVpin < 0 and clvVpin <= 0.40
longSig  = absLong or brkLong
shortSig = absShort or brkShort"""
    elif fam == "session_fix_rebalance_flow":
        sig_block = f"""hUtc = hour(time, "UTC")
inFix = (hUtc >= 0 and hUtc <= 2) or (hUtc >= 7 and hUtc <= 9) or (hUtc >= 13 and hUtc <= 17)
var float fixEntryPx = close
var float lastFixMove = 0.0
var int postFixAge = 999
if inFix and not inFix[1]
    fixEntryPx := close[1]
    postFixAge := 999
else if inFix[1] and not inFix
    lastFixMove := (close[1] - fixEntryPx) / math.max(ta.atr(14), 1e-9)
    postFixAge := 0
else if not inFix
    postFixAge += 1
clvFix = (close - low) / math.max(high - low, 1e-9)
longSig  = not inFix and postFixAge <= 1 and lastFixMove <= {-0.85 * thresh:.2f} and clvFix >= 0.35
shortSig = not inFix and postFixAge <= 1 and lastFixMove >= {0.85 * thresh:.2f} and clvFix <= 0.65"""
    elif fam == "funding_carry_squeeze_asymmetry":
        sig_block = f"""lrC = math.log(math.max(close, 1e-6) / math.max(close[1], 1e-6))
dnC = math.min(lrC, 0.0)
dnSemi = math.sqrt(math.max(ta.sma(dnC * dnC, 60), 1e-12))
crowdC = ta.sma(lrC, 60) / math.max(dnSemi, 1e-6)
peakPos = ta.highest(crowdC, 10)
peakNeg = ta.lowest(crowdC, 10)
hh10C = ta.highest(high[1], 10)
ll10C = ta.lowest(low[1], 10)
atrOkC = ta.atr(14) >= ta.sma(ta.atr(14), 60) * 1.02
longSig  = atrOkC and peakNeg <= {-0.85 * thresh:.2f} and close > hh10C
shortSig = atrOkC and peakPos >= {0.85 * thresh:.2f} and close < ll10C"""
    else:
        sig_block = f"""// Approximation proxy for {fam} ({formula_comment}) — exact math lives in Python/C engine (incl. post_shock_fade, multi_horizon_hurst_switch, asymmetric_skew_trend, macro_rate_trend_breakout, volatility_regime_mean_reversion)!
meanVal  = ta.sma(close, 60)
stdVal   = ta.stdev(close, 60)
zScore   = (close - meanVal) / math.max(stdVal, 1e-6)
longSig  = ta.crossover(zScore, -{thresh:.2f})
shortSig = ta.crossunder(zScore, {thresh:.2f})"""

    # SL calculation block
    if sl_model == "fixed_pct":
        sl_expr = f"close * ({sl_param:.4f} / 100.0)"
    elif sl_model == "fixed_usd":
        sl_expr = f"{sl_param:.4f}"
    elif sl_model == "donchian_hh_ll":
        sl_expr = f"{sl_param:.4f} * 0.5 * (ta.highest(high[1], {sl_lb}) - ta.lowest(low[1], {sl_lb}))"
    else:
        sl_expr = f"{sl_param:.4f} * ta.atr({sl_lb})"

    htf_pine = _TF_MAP.get(regime_tf, "240")
    pine = f"""//@version=5
// PROJECT XAU — Exported Strategy Genome: {gid}
// Status: {status_label} (Do NOT deploy live capital without explicit owner approval & independent verification)
// Entry Family: {fam} | Formula: {formula_comment}
// Entry TF: {entry_tf} | Regime HTF: {regime_tf} | Session: {sess_key}
// SL Model: {sl_model} (param={sl_param}) | TP: {tp_r if tp_on else 'DYNAMIC'}R
strategy("PROJECT_XAU_{gid}", overlay=true, initial_capital=100000, currency=currency.USD,
     commission_type=strategy.commission.cash_per_contract, commission_value=0.07,
     slippage=15, calc_on_every_tick=false, process_orders_on_close=false)

riskPct      = input.float({risk_pct:.2f}, "Risk Per Trade (%)", minval=0.1, maxval=5.0, step=0.1)
slParam      = input.float({sl_param:.3f}, "SL Parameter ({sl_model})", minval=0.1, step=0.1)
tpEnabled    = input.bool({'true' if tp_on else 'false'}, "Enable Fixed TP (R)")
tpR          = input.float({tp_r:.2f}, "Take Profit (R)", minval=0.25, step=0.1)
beEnabled    = input.bool({'true' if be_on else 'false'}, "Enable Break-Even")
beTriggerR   = input.float({be_tr:.2f}, "Break-Even Trigger (R)", minval=0.5, step=0.25)
trailEnabled = input.bool({'true' if trail_on else 'false'}, "Enable ATR Trailing")
trailMult    = input.float({trail_m:.2f}, "Trailing ATR Mult", minval=0.5, step=0.25)
timeEnabled  = input.bool({'true' if time_on else 'false'}, "Enable Time Exit")
maxHoldBars  = input.int({max_hold}, "Max Hold Bars", minval=1)
allowLong    = input.bool({'true' if allow_l else 'false'}, "Allow Long")
allowShort   = input.bool({'true' if allow_s else 'false'}, "Allow Short")
sessInput    = input.session({sess_hours}, "Session Filter ({sess_key})")

// DST-accurate session mask
inSession = not na(time(timeframe.period, sessInput, {sess_tz}))

// Strictly causal closed HTF trend (index [1] + lookahead_off!)
htfEmaFast = request.security(syminfo.tickerid, "{htf_pine}", ta.ema(close, 20)[1], lookahead=barmerge.lookahead_off)
htfEmaSlow = request.security(syminfo.tickerid, "{htf_pine}", ta.ema(close, 50)[1], lookahead=barmerge.lookahead_off)
htfTrend   = htfEmaFast > htfEmaSlow ? 1 : -1

atr14  = ta.atr(14)
slDist = math.max({sl_expr}, 0.10)

{sig_block}

var float entryPx = na
var float initSL  = na
var float curSL   = na
var float initSlD = na
var int   entBar  = na

if strategy.position_size == 0 and inSession
    qty = (strategy.equity * (riskPct / 100.0)) / (slDist + 0.67)
    if allowLong and longSig
        entryPx := close
        initSlD := slDist
        initSL  := close - slDist
        curSL   := initSL
        entBar  := bar_index
        strategy.entry("L", strategy.long, qty=qty)
    else if allowShort and shortSig
        entryPx := close
        initSlD := slDist
        initSL  := close + slDist
        curSL   := initSL
        entBar  := bar_index
        strategy.entry("S", strategy.short, qty=qty)

if strategy.position_size > 0
    if beEnabled and (high - entryPx) >= beTriggerR * initSlD
        curSL := math.max(curSL, entryPx + 0.05 * initSlD)
    if trailEnabled
        curSL := math.max(curSL, high - trailMult * atr14)
    tpLvl = tpEnabled ? (entryPx + tpR * initSlD) : na
    strategy.exit("XL", "L", stop=curSL, limit=tpLvl)
    if timeEnabled and (bar_index - entBar) >= maxHoldBars
        strategy.close("L", comment="TIME_EXIT")

if strategy.position_size < 0
    if beEnabled and (entryPx - low) >= beTriggerR * initSlD
        curSL := math.min(curSL, entryPx - 0.05 * initSlD)
    if trailEnabled
        curSL := math.min(curSL, low + trailMult * atr14)
    tpLvl = tpEnabled ? (entryPx - tpR * initSlD) : na
    strategy.exit("XS", "S", stop=curSL, limit=tpLvl)
    if timeEnabled and (bar_index - entBar) >= maxHoldBars
        strategy.close("S", comment="TIME_EXIT")
"""
    return pine
