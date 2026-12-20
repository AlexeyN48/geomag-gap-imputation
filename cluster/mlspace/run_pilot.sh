#!/usr/bin/env bash
set -euo pipefail

root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$root"

pilot=cluster/mlspace/pilot
expected_config="$pilot/moment_one_step.json"
plan="$pilot/plan.jsonl"
test -r "$expected_config"
test -r "$plan"

# Limit both pip setup and the pilot itself while the GPU is reserved.
if [[ "${1:-}" != --inside-timeout ]]; then
    exec timeout --signal=TERM --kill-after=30s 30m bash "$root/cluster/mlspace/run_pilot.sh" --inside-timeout
fi

venv="$pilot/.venv"
if [[ ! -f "$venv/.ready" ]]; then
    python3.12 -m venv "$venv"
    "$venv/bin/python" -m pip install --no-input --index-url https://download.pytorch.org/whl/cu128 torch==2.11.0
    "$venv/bin/python" -m pip install --no-input -r requirements.txt
    "$venv/bin/python" -m pip check
    touch "$venv/.ready"
fi

"$venv/bin/python" -c '
import json
import torch

with open("cluster/mlspace/pilot/moment_one_step.json", encoding="utf-8") as f:
    cfg = json.load(f)
if cfg["steps"] != 1:
    raise SystemExit("The pilot must be limited to one training step")
if torch.__version__ != "2.11.0+cu128" or not torch.cuda.is_available():
    raise SystemExit(f"Expected PyTorch 2.11.0+cu128 and an available GPU; got {torch.__version__}")
torch.empty(1, device="cuda")
print("Pilot device:", torch.cuda.get_device_name(0), flush=True)
'
"$venv/bin/python" -B -u cluster/mlspace/worker.py "$plan" train.moment_WNG_best_s1234_pilot --retry
