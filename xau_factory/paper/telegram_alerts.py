"""Telegram Bot Alert Formatter & Sender (PAPER_ONLY) for Project XAU."""

from __future__ import annotations

import html
import json
import os
import urllib.request
from typing import Any


def format_telegram_signal_message(payload: dict[str, Any], include_flat_summary: bool = True) -> str:
    """Format a clean Telegram HTML message with active ENTRY / SL / TP / Risk ($) cards."""
    st = payload["portfolio_state"]
    cap = float(payload.get("capital_usd", 100_000.0))
    signals = payload.get("signals", [])
    active = [s for s in signals if s["action"] != "FLAT"]

    lines = [
        "<b>🤖 PROJECT XAU — CANLI SİNYAL (PAPER_ONLY)</b>",
        f"🕒 <code>{html.escape(str(payload['generated_utc']))}</code>",
        f"🌍 Rejim: <b>{html.escape(str(st['macro_regime']))}</b> | Ölçek: <b>{st['portfolio_scale']}x</b> | Kasa: <code>${cap:,.0f}</code>",
        f"📊 Aktif Sinyal: <b>{len(active)} / {st['n_active_sleeves']}</b>",
        "",
    ]

    if active:
        for s in active:
            emoji = "🟢" if s["action"] == "LONG" else "🔴"
            tp_txt = (
                f"<code>{s['take_profit_price']}</code> ({s['tp_r']}R)"
                if s["take_profit_price"] is not None
                else f"Trail <code>{s['trail_atr_mult']}x ATR</code>"
            )
            lines.extend([
                f"{emoji} <b>{s['action']} {html.escape(s['symbol'])}</b> (<code>{s['timeframe']}</code> · <i>{html.escape(s['family'])}</i>)",
                f"   • Giriş Ref: <code>{s['entry_ref_price']}</code>",
                f"   • Stop Loss: <code>{s['stop_loss_price']}</code> (mesafe <code>{s['sl_distance']}</code>)",
                f"   • Take Profit: {tp_txt}",
                f"   • Dinamik Risk: <b>${s['dynamic_risk_usd']:.2f}</b> (ağırlık <code>{s['dynamic_weight_pct']:.2f}%</code>) | Adet: <code>{s['position_units']}</code>",
                "",
            ])
    elif include_flat_summary:
        lines.append("⏸ <i>Son kapalı barlarda yeni giriş sinyali yok (tüm kadro FLAT).</i>")
        for s in signals[:5]:
            lines.append(
                f"   • {html.escape(s['symbol'])} (<code>{s['timeframe']}</code>): Son <b>{s['last_signal_action']}</b> @ <code>{s['last_signal_entry_ref']}</code> ({html.escape(s['last_signal_ts_utc'])})"
            )

    lines.append("\n⚠️ <i>Mod: PAPER_ONLY — Otomatik canlı emir kapalıdır.</i>")
    return "\n".join(lines)


def send_telegram_message(
    text_html: str,
    bot_token: str | None = None,
    chat_id: str | None = None,
    timeout: int = 10,
) -> dict[str, Any]:
    """Send an HTML message via Telegram Bot API (`https://api.telegram.org`)."""
    token = (bot_token or os.environ.get("TG_BOT_TOKEN") or os.environ.get("TELEGRAM_BOT_TOKEN", "")).strip()
    cid = (chat_id or os.environ.get("TELEGRAM_CHAT_ID", "")).strip()
    if not token or not cid:
        raise RuntimeError(
            "Missing TELEGRAM_BOT_TOKEN or TELEGRAM_CHAT_ID. "
            "Save TELEGRAM_BOT_TOKEN via credential card and pass --telegram-chat-id (or TELEGRAM_CHAT_ID)."
        )
    url = f"https://api.telegram.org/bot{token}/sendMessage"
    body = json.dumps({
        "chat_id": cid,
        "text": text_html,
        "parse_mode": "HTML",
        "disable_web_page_preview": True,
    }).encode("utf-8")
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))
