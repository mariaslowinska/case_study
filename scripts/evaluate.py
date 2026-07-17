"""Stage 4 — evaluate the fine-tuned model on the held-out test split.

Runs the model on each test prompt (deterministic output, no randomness),
parses the predicted value(s), and reports MAE / RMSE / format-compliance
per target channel and pooled, against a last-value-carried-forward
baseline, plus a per-step-ahead breakdown. An example only counts as valid
if all of its predicted steps parsed.

Run:
    python scripts/evaluate.py --adapter outputs/adapter
"""

from __future__ import annotations

import argparse
import json
import re
import time

import numpy as np
import torch

from transformers import AutoModelForCausalLM, AutoTokenizer

from pathlib import Path

from config import CHANNELS, EXAMPLES_DIR, OUTPUT_DIR


def load_jsonl(path):
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def extract_predictions(generated_text, k):
    """First k number-like substrings, or None if fewer than k were found."""
    matches = re.findall(r"-?\d+\.?\d*", generated_text)
    if len(matches) < k:
        return None
    return [float(m) for m in matches[:k]]


def evaluate_model(model, tokenizer, examples, device, max_new_tokens=8, log_every=200):
    results = []
    model.eval()
    start = time.monotonic()
    total = len(examples)
    for i, ex in enumerate(examples, start=1):
        true_vals = [float(v) for v in ex["completion"].split(",")]
        inputs = tokenizer(ex["prompt"] + "\n", return_tensors="pt").to(device)
        with torch.no_grad():
            output_ids = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,  # always pick the top choice -> repeatable results
                pad_token_id=tokenizer.pad_token_id,
            )
        generated = tokenizer.decode(
            output_ids[0][inputs["input_ids"].shape[1] :],
            skip_special_tokens=True,
        )
        pred = extract_predictions(generated, len(true_vals))
        results.append(
            {
                "target": ex["target"],
                "true": true_vals,
                "pred": pred,
                "last_value": float(ex["last_value"]),
                "raw_output": generated,
                "valid": pred is not None,
            }
        )
        if i % log_every == 0 or i == total:
            elapsed = time.monotonic() - start
            rate = i / elapsed if elapsed > 0 else 0.0
            eta = (total - i) / rate if rate > 0 else 0.0
            print(
                f"  [{i}/{total}] {rate:.1f} examples/s, "
                f"elapsed {elapsed/60:.1f} min, ETA {eta/60:.1f} min"
            )
    return results


def _metrics(rows):
    """MAE/RMSE/compliance for a list of result rows plus the naive baseline.

    baseline_mae_all uses every example; baseline_mae_on_valid uses only
    examples the model itself parsed (fair, like-for-like). Pooled mae/rmse
    flatten errors across all predicted steps; per_step_ahead breaks them
    down by how many steps ahead each value was.
    """
    total = len(rows)
    if total == 0:
        return None
    valid = [r for r in rows if r["valid"]]
    k = len(rows[0]["true"])

    errors = [abs(p - t) for r in valid for p, t in zip(r["pred"], r["true"])]
    base_all = [abs(r["last_value"] - t) for r in rows for t in r["true"]]
    base_valid = [abs(r["last_value"] - t) for r in valid for t in r["true"]]

    per_step_ahead = []
    for i in range(k):
        step_err = [abs(r["pred"][i] - r["true"][i]) for r in valid]
        step_base = [abs(r["last_value"] - r["true"][i]) for r in valid]
        per_step_ahead.append(
            {
                "mae": float(np.mean(step_err)) if step_err else None,
                "baseline_mae": float(np.mean(step_base)) if step_base else None,
            }
        )

    return {
        "n_total": total,
        "n_valid": len(valid),
        "n_format_failures": total - len(valid),
        "format_compliance_rate": len(valid) / total,
        "predict_steps": k,
        "mae": float(np.mean(errors)) if errors else None,
        "rmse": float(np.sqrt(np.mean(np.square(errors)))) if errors else None,
        "baseline_mae_all": float(np.mean(base_all)) if base_all else None,
        "baseline_mae_on_valid": float(np.mean(base_valid)) if base_valid else None,
        "per_step_ahead": per_step_ahead,
    }


def summarize_results(results):
    summary = {"pooled": _metrics(results), "per_channel": {}}
    for ch in CHANNELS:
        rows = [r for r in results if r["target"] == ch]
        summary["per_channel"][ch] = _metrics(rows)
    return summary


def _print_row(name, m):
    if m is None:
        print(f"{name:<8} (no examples)")
        return
    mae = f"{m['mae']:.3f}" if m["mae"] is not None else "n/a"
    rmse = f"{m['rmse']:.3f}" if m["rmse"] is not None else "n/a"
    base = f"{m['baseline_mae_on_valid']:.3f}" if m["baseline_mae_on_valid"] is not None else "n/a"
    print(
        f"{name:<8} n={m['n_total']:<6} compliance={m['format_compliance_rate']:.3f} "
        f"MAE={mae:<8} RMSE={rmse:<8} baseMAE(on valid)={base:<8} "
        f"fails={m['n_format_failures']}"
    )
    if m["predict_steps"] > 1:
        for i, step in enumerate(m["per_step_ahead"], start=1):
            smae = f"{step['mae']:.3f}" if step["mae"] is not None else "n/a"
            sbase = f"{step['baseline_mae']:.3f}" if step["baseline_mae"] is not None else "n/a"
            print(f"    step+{i}: MAE={smae:<8} baseMAE={sbase:<8}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model-name",
        required=True,
        help="HuggingFace Hub ID or local path to the base model.",
    )
    parser.add_argument(
        "--adapter",
        default=str(OUTPUT_DIR / "adapter"),
        help="Path to the trained LoRA adapter. Pass 'none' to eval the base model.",
    )
    parser.add_argument("--max-new-tokens", type=int, default=24)
    parser.add_argument("--limit", type=int, default=0, help="Cap test examples (0 = all).")
    parser.add_argument("--out", default=str(OUTPUT_DIR / "eval_results.json"))
    parser.add_argument("--examples-dir", default=str(EXAMPLES_DIR))
    parser.add_argument(
        "--test-file",
        default=None,
        help="Exact test JSONL to evaluate, overriding <examples-dir>/test.jsonl.",
    )
    args = parser.parse_args()

    test_path = Path(args.test_file) if args.test_file else Path(args.examples_dir) / "test.jsonl"
    examples = load_jsonl(test_path)
    if args.limit:
        examples = examples[: args.limit]
    print(f"Evaluating on {len(examples)} test examples.")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(args.model_name, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    if device == "cuda":
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    else:
        dtype = torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name, trust_remote_code=True, torch_dtype=dtype
    )

    if args.adapter.lower() != "none":
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, args.adapter)
        print(f"Loaded LoRA adapter from {args.adapter}")
    else:
        print("Evaluating BASE model (no adapter).")

    model.to(device)

    results = evaluate_model(
        model, tokenizer, examples, device, max_new_tokens=args.max_new_tokens
    )
    summary = summarize_results(results)

    print("\n=== Results (MAE/RMSE over parsed predictions only) ===")
    _print_row("POOLED", summary["pooled"])
    for ch in CHANNELS:
        _print_row(ch, summary["per_channel"][ch])
    print("\nBaseline = last-value-carried-forward.")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "results": results}, f, indent=2)
    print(f"\nWrote full results to {args.out}")


if __name__ == "__main__":
    main()
