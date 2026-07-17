"""Stage 2 — turn cached per-case signals into forecasting examples.

Downsamples each case, slides a window over it, and writes one prompt/
completion pair per window to train/val/test JSONL. Cases are split by
caseid first, so no patient appears in more than one split.

Run:
    python scripts/build_examples.py
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import pandas as pd

from config import (
    CASES_META_FILENAME,
    CHANNELS,
    DEFAULT_INTERVAL,
    EXAMPLES_DIR,
    PREDICT_STEPS,
    RAW_DIR,
    SEED,
    TEST_FRAC,
    VAL_FRAC,
    WINDOW_X,
    make_example,
    split_caseids,
)


def case_examples(df, x, stride, max_windows, rng, predict_steps, interval_seconds):
    """Yield example dicts for one case by sliding a length-(x+predict_steps) window."""
    win_len = x + predict_steps
    n = len(df)
    if n < win_len:
        return

    starts = list(range(0, n - win_len + 1, stride))
    if max_windows and len(starts) > max_windows:
        starts = rng.sample(starts, max_windows)
        starts.sort()

    for s in starts:
        window = df.iloc[s : s + win_len].reset_index(drop=True)
        yield make_example(
            window, x=x, predict_steps=predict_steps, interval_seconds=interval_seconds
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--x", type=int, default=WINDOW_X, help="History points shown.")
    parser.add_argument("--stride", type=int, default=1, help="Window step.")
    parser.add_argument(
        "--max-windows-per-case",
        type=int,
        default=200,
        help="Cap windows per case (0 = unlimited).",
    )
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--val-frac", type=float, default=VAL_FRAC)
    parser.add_argument("--test-frac", type=float, default=TEST_FRAC)
    parser.add_argument(
        "--sample-every",
        type=int,
        default=12,
        help="Take every Nth cached row before windowing (12 -> ~1-per-minute "
        "from the 5s cache).",
    )
    parser.add_argument("--predict-steps", type=int, default=PREDICT_STEPS)
    parser.add_argument("--out-dir", default=str(EXAMPLES_DIR))
    args = parser.parse_args()
    out_dir = Path(args.out_dir)
    interval_seconds = DEFAULT_INTERVAL * args.sample_every

    random.seed(args.seed)
    rng = random.Random(args.seed)

    meta_path = RAW_DIR / CASES_META_FILENAME
    if not meta_path.exists():
        raise SystemExit(f"{meta_path} not found — run fetch_data.py first.")
    meta = pd.read_csv(meta_path)

    available = {
        int(p.stem.split("_")[1]) for p in RAW_DIR.glob("case_*.parquet")
    }
    meta = meta[meta["caseid"].astype(int).isin(available)].reset_index(drop=True)
    if meta.empty:
        raise SystemExit("No cached case parquet files found.")

    train_ids, val_ids, test_ids = split_caseids(
        meta["caseid"], args.val_frac, args.test_frac, args.seed
    )
    split_of = {}
    for cid in train_ids:
        split_of[cid] = "train"
    for cid in val_ids:
        split_of[cid] = "val"
    for cid in test_ids:
        split_of[cid] = "test"

    out_dir.mkdir(parents=True, exist_ok=True)
    writers = {
        name: open(out_dir / f"{name}.jsonl", "w", encoding="utf-8")
        for name in ("train", "val", "test")
    }
    counts = {"train": 0, "val": 0, "test": 0}

    try:
        for caseid in meta["caseid"].astype(int):
            split = split_of[caseid]
            df = pd.read_parquet(RAW_DIR / f"case_{caseid}.parquet")[CHANNELS]
            if args.sample_every > 1:
                df = df.iloc[:: args.sample_every].reset_index(drop=True)

            for ex in case_examples(
                df,
                x=args.x,
                stride=args.stride,
                max_windows=args.max_windows_per_case or 0,
                rng=rng,
                predict_steps=args.predict_steps,
                interval_seconds=interval_seconds,
            ):
                ex["caseid"] = caseid
                writers[split].write(json.dumps(ex) + "\n")
                counts[split] += 1
    finally:
        for w in writers.values():
            w.close()

    print("Split by caseid:")
    print(f"  train: {len(train_ids)} cases, {counts['train']} examples")
    print(f"  val:   {len(val_ids)} cases, {counts['val']} examples")
    print(f"  test:  {len(test_ids)} cases, {counts['test']} examples")
    print(f"Wrote JSONL to {out_dir}")


if __name__ == "__main__":
    main()
