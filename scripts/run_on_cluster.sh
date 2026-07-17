#!/usr/bin/env bash
# Cluster train + eval — stages 3-4. Data must already be uploaded to
# data/examples/. Fully offline: uses the local Qwen checkpoint, no
# HuggingFace access.

set -euo pipefail

cd "$(dirname "$0")/.."

# The container ships torch but not transformers/peft/accelerate — install
# into a persistent dir on /netscratch. peft is pinned: newer versions
# fail on this container's older bundled torchao even though we don't use it.
export PYTHONUSERBASE="${PYTHONUSERBASE:-/netscratch/mslowinska/pyenv}"
export PATH="$PYTHONUSERBASE/bin:$PATH"
pip install --user -q transformers accelerate "peft==0.13.2"

export MODEL_NAME="${MODEL_NAME:-/ds/models/llms/Qwen2.5-0.5B-Instruct}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

echo "== Environment =="
echo "MODEL_NAME = $MODEL_NAME"
python -c "import torch; print('cuda:', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"

echo "== Stage 3: LoRA fine-tune =="
python scripts/train.py --model-name "$MODEL_NAME" --epochs 3 --batch-size 16

echo "== Stage 4: evaluate (fine-tuned, full test set) =="
python scripts/evaluate.py --model-name "$MODEL_NAME" --adapter outputs/adapter --out outputs/eval_results.json

echo "== Done. Results in outputs/ =="
