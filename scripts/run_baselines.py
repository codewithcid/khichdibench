"""Reproduce the baseline leaderboard on a single small GPU (tested on a 4 GB RTX 3050).

    uv run python scripts/run_baselines.py            # all models below
    uv run python scripts/run_baselines.py Qwen/Qwen2.5-0.5B-Instruct

Each model is run in its own process so GPU memory is released between models.
A model that fails (e.g. out of memory) is reported and skipped.
"""

from __future__ import annotations

import os
import subprocess
import sys

LIMIT = "300"

# (model id, batch size). Ungated models only, so no HF token is needed.
MODELS = [
    ("Qwen/Qwen2.5-0.5B-Instruct", 32),
    ("Qwen/Qwen3-0.6B", 32),
    ("Qwen/Qwen2.5-1.5B-Instruct", 16),
    ("Qwen/Qwen3-1.7B", 8),
    ("HuggingFaceTB/SmolLM2-1.7B-Instruct", 8),
]


def main() -> int:
    wanted = set(sys.argv[1:])
    failed = []
    for model, bs in MODELS:
        if wanted and model not in wanted:
            continue
        print(f"\n=== {model} ===", flush=True)
        cmd = [sys.executable, "-m", "khichdibench.cli", "run", "--backend", "hf",
               "--model", model, "--limit", LIMIT, "--batch-size", str(bs)]
        if subprocess.call(cmd, env=os.environ | {"PYTHONUNBUFFERED": "1"}) != 0:
            failed.append(model)
    subprocess.call([sys.executable, "-m", "khichdibench.cli", "report",
                     "--write", "LEADERBOARD.md"])
    if failed:
        print("FAILED:", ", ".join(failed))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
