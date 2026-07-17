"""Stage 1 — pull and clean per-case vital-sign tracks from VitalDB.

Downloads only the four channels we need per case via the vitaldb API (never the
94 GB bulk archive), applies physiological artifact filters, and caches one
Parquet file per case under data/raw/. Also writes cases_meta.csv holding the
clinical context used later for prompt construction.

Run:
    python scripts/fetch_data.py --max-cases 1000
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

import vitaldb

from config import (
    CASES_META_FILENAME,
    CHANNELS,
    CLINICAL_URL,
    DEFAULT_INTERVAL,
    PHYSIO_RANGES,
    RAW_DIR,
    TRACKS,
)

# Clinical columns kept for prompt construction / case selection.
META_COLS = ["caseid", "age", "sex", "asa", "ane_type", "emop", "opname"]


def select_cases(clinical: pd.DataFrame) -> pd.DataFrame:
    """Filter clinical_data.csv to usable cases.

    Requires an arterial line (aline1 non-null) so ART_MBP is continuous, plus
    non-null age/ane_type so the prompt context is informative. ane_type is kept
    as a real (varying) field rather than hardcoded to 'General'.
    """
    mask = (
        clinical["aline1"].notna()
        & clinical["age"].notna()
        & clinical["ane_type"].notna()
    )
    cases = clinical[mask][META_COLS].dropna()
    return cases.reset_index(drop=True)


def load_clean_case(caseid: int, interval: int) -> pd.DataFrame:
    """Pull the 4 tracks for one case and apply physiological range filters."""
    arr = vitaldb.load_case(caseid, TRACKS, interval=interval)
    if arr is None or len(arr) == 0:
        return pd.DataFrame(columns=CHANNELS)

    df = pd.DataFrame(np.asarray(arr), columns=CHANNELS)

    mask = pd.Series(True, index=df.index)
    for ch, (lo, hi) in PHYSIO_RANGES.items():
        mask &= df[ch].between(lo, hi)
    df = df[mask]

    return df.dropna().reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--max-cases",
        type=int,
        default=1000,
        help="Maximum number of arterial-line cases to fetch. Patient diversity "
        "(distinct cases) matters more than windows per case, so prefer raising "
        "this over --max-windows-per-case.",
    )
    parser.add_argument(
        "--interval",
        type=int,
        default=DEFAULT_INTERVAL,
        help="Resampling interval in seconds.",
    )
    parser.add_argument(
        "--min-rows",
        type=int,
        default=200,
        help="Drop cases with fewer than this many rows after cleaning "
        "(arterial lines dampen/flush, producing dropouts).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Re-fetch cases even if a cached parquet already exists.",
    )
    args = parser.parse_args()

    RAW_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Loading clinical data from {CLINICAL_URL}")
    clinical = pd.read_csv(CLINICAL_URL)
    cases = select_cases(clinical)
    print(f"{len(cases)} arterial-line cases pass clinical filters.")

    cases = cases.head(args.max_cases)

    kept_meta = []
    for i, row in enumerate(cases.itertuples(index=False), start=1):
        caseid = int(row.caseid)
        out_path = RAW_DIR / f"case_{caseid}.parquet"

        if out_path.exists() and not args.overwrite:
            kept_meta.append(row._asdict())
            print(f"[{i}/{len(cases)}] case {caseid}: cached, skipping.")
            continue

        try:
            df = load_clean_case(caseid, args.interval)
        except Exception as exc:  # network / API hiccups shouldn't kill the run
            print(f"[{i}/{len(cases)}] case {caseid}: FAILED ({exc}); skipping.")
            continue

        if len(df) < args.min_rows:
            print(
                f"[{i}/{len(cases)}] case {caseid}: only {len(df)} clean rows "
                f"(< {args.min_rows}); dropping."
            )
            continue

        df.to_parquet(out_path, index=False)
        kept_meta.append(row._asdict())
        print(f"[{i}/{len(cases)}] case {caseid}: saved {len(df)} rows.")

    if not kept_meta:
        raise SystemExit("No cases were kept — nothing to write.")

    meta_df = pd.DataFrame(kept_meta)[META_COLS]
    meta_path = RAW_DIR / CASES_META_FILENAME
    meta_df.to_csv(meta_path, index=False)
    print(f"\nWrote metadata for {len(meta_df)} cases -> {meta_path}")


if __name__ == "__main__":
    main()
