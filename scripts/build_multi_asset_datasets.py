"""Build sealed UTC Parquet datasets for all 10 new multi-asset instruments.

Usage:
  .venv/bin/python -u scripts/build_multi_asset_datasets.py --group crypto
  .venv/bin/python -u scripts/build_multi_asset_datasets.py --group fx_carry
  .venv/bin/python -u scripts/build_multi_asset_datasets.py --group fx_major
  .venv/bin/python -u scripts/build_multi_asset_datasets.py --group indices_oil
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from xau_factory.data.asset_registry import ASSET_SPECS, MULTI_SEALED_DIR
from xau_factory.data.ingest_multi_asset import ingest_binance_15m_asset, ingest_histdata_asset

GROUPS = {
    "crypto": ["BTCUSDT", "ETHUSDT"],
    "fx_carry": ["USDJPY", "GBPJPY", "AUDJPY"],
    "fx_major": ["EURUSD", "USDCAD"],
    "indices_oil": ["SPXUSD", "NSXUSD", "BCOUSD"],
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--group", choices=list(GROUPS.keys()) + ["all"], required=True)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    syms = [s for g in GROUPS.values() for s in g] if args.group == "all" else GROUPS[args.group]
    MULTI_SEALED_DIR.mkdir(parents=True, exist_ok=True)
    manifest_path = MULTI_SEALED_DIR / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}

    for sym in syms:
        spec = ASSET_SPECS[sym]
        if spec.source == "histdata_m1":
            aud = ingest_histdata_asset(spec, force=args.force)
        elif spec.source == "binance_15m":
            aud = ingest_binance_15m_asset(spec, force=args.force)
        else:
            continue
        manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
        manifest[sym] = aud
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print(f"[Manifest] Updated {manifest_path} with {len(manifest)} multi-asset entries.")


if __name__ == "__main__":
    main()
