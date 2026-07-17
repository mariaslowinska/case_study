"""Shared configuration and prompt-construction logic.

Imported by fetch_data.py, build_examples.py, train.py and evaluate.py so the
prompt format is defined in exactly one place.
"""

from __future__ import annotations

import random
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"                    # cached per-case parquet + clinical meta
EXAMPLES_DIR = DATA_DIR / "examples"          # train/val/test JSONL
OUTPUT_DIR = REPO_ROOT / "outputs"            # trained adapter + eval results
CASES_META_FILENAME = "cases_meta.csv"

CLINICAL_URL = "https://physionet.org/files/vitaldb/1.0.0/clinical_data.csv?download"

# Order must match CHANNELS — vitaldb.load_case returns columns in track order.
TRACKS = [
    "Solar8000/PLETH_SPO2",  # -> spo2
    "Solar8000/HR",          # -> hr
    "Solar8000/RR_CO2",      # -> rr
    "Solar8000/ART_MBP",     # -> bp
]

CHANNELS = ["spo2", "hr", "rr", "bp"]

LABELS = {
    "spo2": "Oxygen saturation (%)",
    "hr": "Heart rate (bpm)",
    "rr": "Respiratory rate (breaths per minute)",
    "bp": "Mean arterial pressure (mm Hg)",
}

# Rows with any channel outside its range are dropped as artifacts.
PHYSIO_RANGES = {
    "spo2": (50, 100),
    "hr": (20, 250),
    "rr": (0, 60),
    "bp": (20, 200),
}

WINDOW_X = 10                 # history points shown for the target channel
PREDICT_STEPS = 3             # future values withheld and predicted
DEFAULT_INTERVAL = 5          # seconds between samples as fetched from VitalDB

VAL_FRAC = 0.15
TEST_FRAC = 0.15
SEED = 42


def split_caseids(caseids, val_frac, test_frac, seed):
    """Deterministically partition caseids into train/val/test."""
    ids = sorted(int(c) for c in caseids)
    rng = random.Random(seed)
    rng.shuffle(ids)

    n = len(ids)
    n_test = max(1, int(round(n * test_frac)))
    n_val = max(1, int(round(n * val_frac)))
    if n_test + n_val >= n:
        n_test = max(1, n // 5)
        n_val = max(1, n // 5)

    test = set(ids[:n_test])
    val = set(ids[n_test : n_test + n_val])
    train = set(ids[n_test + n_val :])
    return train, val, test


def _interval_desc(interval_seconds: int) -> str:
    """Human-readable sampling-rate phrase for the prompt."""
    if interval_seconds % 60 == 0:
        minutes = interval_seconds // 60
        return "1-minute intervals" if minutes == 1 else f"{minutes}-minute intervals"
    return f"{interval_seconds}-second intervals"


def _windowed_lines(window_df, x: int, predict_steps: int):
    """Slide over one window: pick a target channel, withhold its last
    predict_steps values, format every channel as one comma-separated line."""
    target = random.choice(CHANNELS)
    ordered = [ch for ch in CHANNELS if ch != target] + [target]

    lines = []
    last_value = None
    for ch in ordered:
        vals = window_df[ch].round().astype(int).tolist()
        if ch == target:
            vals = vals[:x]
            last_value = vals[-1]           # last observed -> baseline prediction
        else:
            vals = vals[: x + predict_steps]
        lines.append(f"{LABELS[ch]}: {','.join(map(str, vals))}")

    future = window_df[target].iloc[x : x + predict_steps].round().astype(int).tolist()
    completion = ",".join(map(str, future))
    return lines, target, last_value, completion


def _task_line(target: str, predict_steps: int) -> str:
    label = LABELS[target].split(" (")[0].lower()
    if predict_steps == 1:
        return f"Predict the next {label} measurement."
    return f"Predict the next {predict_steps} {label} measurements."


def make_example(
    window_df,
    x: int = WINDOW_X,
    predict_steps: int = PREDICT_STEPS,
    interval_seconds: int = DEFAULT_INTERVAL,
):
    """Build one forecasting example from a window of (x + predict_steps) points."""
    lines, target, last_value, completion = _windowed_lines(window_df, x, predict_steps)

    prompt = (
        f"The following vital signs were recorded at {_interval_desc(interval_seconds)}:\n\n"
        + "\n".join(lines)
        + f"\n\n{_task_line(target, predict_steps)}"
    )

    return {
        "prompt": prompt,
        "completion": completion,
        "target": target,
        "last_value": last_value,
    }
