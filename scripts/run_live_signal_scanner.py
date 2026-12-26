"""CLI Scanner: Generates live dynamic PAPER_ONLY order & alert sheets for Project XAU."""

from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from xau_factory.paper.live_signal_engine import generate_phase8_live_signals


def main() -> None:
    ap = argparse.ArgumentParser(description="Project XAU Dynamic Live Signal & Alert Scanner (PAPER_ONLY)")
    ap.add_argument("--capital", type=float, default=100_000.0, help="Account capital in USD (default 100000)")
    ap.add_argument("--fetch-live", action="store_true", help="Fetch latest closed bars from Binance/Yahoo before scanning")
    ap.add_argument("--telegram", action="store_true", help="Send formatted HTML alert to Telegram (uses TELEGRAM_BOT_TOKEN & TELEGRAM_CHAT_ID)")
    ap.add_argument("--telegram-chat-id", type=str, default="", help="Telegram chat ID override")
    ap.add_argument("--webhook-url", type=str, default="", help="Optional JSON webhook URL (Discord/Telegram relay)")
    ap.add_argument("--journal-db", type=str, default="artifacts/paper_autonomous_journal.sqlite", help="SQLite PAPER_ONLY signal journal")
    args = ap.parse_args()

    payload = generate_phase8_live_signals(ROOT, capital_usd=args.capital, fetch_live=args.fetch_live)
    out_dir = ROOT / "deliverables" / "phase8"
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "live_signals_latest.json"
    md_path = out_dir / "LIVE_SIGNAL_SHEET.md"

    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    st = payload["portfolio_state"]
    import sqlite3
    jdb = ROOT / args.journal_db
    jdb.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(str(jdb)) as conn:
        conn.execute(
            "CREATE TABLE IF NOT EXISTS autonomous_signal_log ("
            "id INTEGER PRIMARY KEY AUTOINCREMENT, ts_utc TEXT, mode TEXT, macro_regime TEXT, "
            "scale REAL, sleeve_id TEXT, symbol TEXT, timeframe TEXT, action TEXT, "
            "entry_ref REAL, stop_loss REAL, take_profit REAL, risk_usd REAL, units REAL)"
        )
        for s in payload["signals"]:
            if s["action"] != "FLAT":
                conn.execute(
                    "INSERT INTO autonomous_signal_log (ts_utc, mode, macro_regime, scale, sleeve_id, symbol, timeframe, action, entry_ref, stop_loss, take_profit, risk_usd, units) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (payload["generated_utc"], "PAPER_ONLY", st["macro_regime"], st["portfolio_scale"],
                     s["sleeve_id"], s["symbol"], s["timeframe"], s["action"], s["entry_ref_price"],
                     s["stop_loss_price"], s["take_profit_price"], s["dynamic_risk_usd"], s["position_units"]),
                )

    lines = [
        "# PROJECT XAU — Dinamik Canlı Sinyal & Emir Kartı (`PAPER_ONLY`)",
        "",
        f"- **Tarih:** `{payload['generated_utc']}` | **Sermaye:** `\\${payload['capital_usd']:,.0f}`",
        f"- **Dinamik Beyin:** `{st['router']}` | **Makro Rejim:** `{st['macro_regime']}` | **Ölçek (`scale`):** `{st['portfolio_scale']}x` | **Güncel CompDD:** `{st['current_comp_dd_pct']}%`",
        f"- **Aktif Kadro:** `{st['n_active_sleeves']}` strateji | **Son Barda Aktif Sinyal:** `{st['n_live_entries_now']}`",
        "",
        "| Varlık | TF | Strateji | Sinyal | Giriş Ref | Stop Loss (`SL`) | Take Profit (`TP`) | Dinamik Ağırlık | Risk (`\\$`) | Son Sinyal Geçmişi |",
        "| :--- | :--- | :--- | :---: | ---: | ---: | :--- | ---: | ---: | :--- |",
    ]
    for s in payload["signals"]:
        sl_s = f"`{s['stop_loss_price']}`" if s["stop_loss_price"] is not None else "—"
        if s["take_profit_price"] is not None:
            tp_s = f"`{s['take_profit_price']}` (`{s['tp_r']}R`)"
        elif s["trail_atr_mult"] > 0:
            tp_s = f"Trail `{s['trail_atr_mult']}x ATR`"
        else:
            tp_s = "Dinamik"
        last_s = f"{s['last_signal_action']} ({s['last_signal_ts_utc']} @ `{s['last_signal_entry_ref']}`, SL=`{s['last_signal_sl']}`)"
        lines.append(
            f"| **{s['symbol']}** | `{s['timeframe']}` | `{s['family']}` | **{s['action']}** | `{s['entry_ref_price']}` | {sl_s} | {tp_s} | `{s['dynamic_weight_pct']:.2f}%` | `\\${s['dynamic_risk_usd']:.2f}` | {last_s} |"
        )
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"=== PAPER_ONLY LIVE SIGNAL SCANNER ({st['macro_regime']} | scale={st['portfolio_scale']}x) ===")
    for s in payload["signals"]:
        print(" ", s["alert_message"])
    print(f"Saved: {json_path}, {md_path} & {jdb}")

    if args.telegram:
        from xau_factory.paper.telegram_alerts import format_telegram_signal_message, send_telegram_message
        tg_msg = format_telegram_signal_message(payload)
        resp = send_telegram_message(tg_msg, chat_id=args.telegram_chat_id or None)
        print(f"[TELEGRAM] ok={resp.get('ok')}")

    if args.webhook_url:
        active_alerts = [s["alert_message"] for s in payload["signals"] if s["action"] != "FLAT"]
        body = {
            "content": "\n".join(active_alerts) if active_alerts else f"[PAPER_ONLY] {st['macro_regime']} | Active signals: 0 / {st['n_active_sleeves']}"
        }
        req = urllib.request.Request(
            args.webhook_url,
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=10) as resp:
            print(f"[WEBHOOK] HTTP {resp.status}")


if __name__ == "__main__":
    main()
