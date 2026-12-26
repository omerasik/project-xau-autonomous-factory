"""End-to-end builder for sealed XAU/USD M1 UTC + causal FRED macro datasets."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from xau_factory.data.ingest_fred import build_fred_causal_parquet
from xau_factory.data.ingest_hf import fetch_and_build_hf_parquet
from xau_factory.data.ingest_histdata import fetch_and_build_histdata_parquet
from xau_factory.data.timezone_audit import build_sealed_xau_dataset


def main() -> None:
    data_dir = ROOT / "data"
    raw_hd = data_dir / "raw" / "histdata"
    raw_hf = data_dir / "raw" / "hf"
    raw_fred = data_dir / "raw" / "fred"
    sealed_dir = data_dir / "sealed"
    sealed_dir.mkdir(parents=True, exist_ok=True)

    hd_parquet = raw_hd / "histdata_xauusd_m1_utc.parquet"
    hf_parquet = raw_hf / "hf_zombitx64_xauusd_m1_raw.parquet"

    print("=== 1. HistData XAU/USD M1 (2009-2026) ===")
    if not hd_parquet.exists():
        hd_info = fetch_and_build_histdata_parquet(raw_hd, hd_parquet, years=range(2009, 2026), include_2026_months=True)
        print(json.dumps(hd_info, indent=2))
    else:
        print(f"Using cached {hd_parquet}")

    print("=== 2. HuggingFace ZombitX64 XAU/USD M1 (2004-2025) ===")
    if not hf_parquet.exists():
        hf_info = fetch_and_build_hf_parquet(raw_hf, hf_parquet)
        print(json.dumps(hf_info, indent=2))
    else:
        print(f"Using cached {hf_parquet}")

    print("=== 3. FRED Causal Macro Series (optional, fast-fail) ===")
    fred_out = sealed_dir / "fred_macro_causal.parquet"
    if not fred_out.exists():
        try:
            fred_info = build_fred_causal_parquet(raw_fred, fred_out)
            (sealed_dir / "fred_manifest.json").write_text(json.dumps(fred_info, indent=2), encoding="utf-8")
            print(json.dumps(fred_info, indent=2))
        except Exception as exc:
            print(f"[FRED] Skipping optional FRED series due to timeout/error: {exc}")
    else:
        print(f"Using cached {fred_out}")

    print("=== 4. Empirical Timezone Audit & Seal Canonical M1 UTC Dataset ===")
    manifest = build_sealed_xau_dataset(
        hd_parquet=hd_parquet,
        hf_parquet=hf_parquet if hf_parquet.exists() else None,
        sealed_out=sealed_dir / "xauusd_m1_utc.parquet",
        audit_out=sealed_dir / "data_audit.json",
        manifest_out=sealed_dir / "manifest.json",
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
