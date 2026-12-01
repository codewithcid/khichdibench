"""Hugging Face Hub checks for the automatic leaderboard.

The leaderboard evaluates models on free GitHub Actions CPU runners (4 vCPU, 16 GB RAM), so a
model must be small, ungated, stored as safetensors (no pickle code on load), runnable without
``trust_remote_code``, and have a chat template. ``eligibility`` decides; it is a pure function
of the Hub's model-info JSON so it can be unit-tested offline.
"""

from __future__ import annotations

import datetime as dt
import re

API = "https://huggingface.co/api/models"
EXPAND = ["safetensors", "gated", "sha", "pipeline_tag", "config", "siblings", "cardData",
          "createdAt", "downloads"]
MAX_PARAMS = 3.2e9          # largest model that fits a 16 GB runner (fp32 to 2.6B, bf16 above)
FP32_MAX_PARAMS = 2.6e9
MIN_PARAMS = 3e7            # below this the Hub's count is wrong or it isn't a chat model
MODEL_ID = re.compile(r"^[A-Za-z0-9][\w.-]*/[\w.-]+$")

# Organisations whose new small chat models are evaluated automatically (weekly).
WATCHED_AUTHORS = [
    "Qwen", "google", "microsoft", "HuggingFaceTB", "ibm-granite", "meta-llama", "mistralai",
    "allenai", "nvidia", "LiquidAI", "CohereLabs", "tiiuae", "sarvamai", "ai4bharat",
    "krutrim-ai-labs",
]


def _get(url: str, params=None, token: str | None = None):
    import httpx

    headers = {"Authorization": f"Bearer {token}"} if token else {}
    r = httpx.get(url, params=params, headers=headers, timeout=30, follow_redirects=True)
    if r.status_code in (401, 404):
        return None
    r.raise_for_status()
    return r.json()


def model_info(model_id: str, token: str | None = None) -> dict | None:
    if not MODEL_ID.match(model_id):
        return None
    return _get(f"{API}/{model_id}", [("expand[]", e) for e in EXPAND], token)


def params(info: dict) -> int | None:
    total = (info.get("safetensors") or {}).get("total")
    return total if total and total >= MIN_PARAMS else None


def eligibility(info: dict | None, max_params: float = MAX_PARAMS) -> tuple[bool, str]:
    """(ok, reason). The reason is shown to whoever requested the model."""
    if not info:
        return False, "model not found on the Hugging Face Hub (or it's private)"
    if info.get("gated"):
        return False, "the model is gated (needs accepted terms), so the runner can't download it"
    if info.get("pipeline_tag") not in (None, "text-generation", "image-text-to-text"):
        return False, f"pipeline is `{info.get('pipeline_tag')}`, not text generation"
    files = [s["rfilename"] for s in info.get("siblings") or []]
    if not any(f.endswith(".safetensors") for f in files):
        return False, "no safetensors weights (pickle weights can run code on load)"
    cfg = info.get("config") or {}
    if cfg.get("auto_map"):
        return False, "the model needs `trust_remote_code`, which the runner doesn't allow"
    has_template = "chat_template" in (cfg.get("tokenizer_config") or {}) or \
        "chat_template.jinja" in files
    if not has_template:
        return False, "no chat template (base models aren't evaluated; try the instruct version)"
    n = params(info)
    if n is None:
        return False, "the Hub doesn't report a parameter count for this model"
    if n > max_params:
        return False, (f"{n / 1e9:.1f}B parameters; the free CPU runner fits up to "
                       f"{max_params / 1e9:.1f}B. Run it yourself and open a PR with the result.")
    return True, f"{n / 1e9:.2f}B parameters"


def dtype_for(info: dict) -> str:
    n = params(info) or 0
    return "float32" if n <= FP32_MAX_PARAMS else "bfloat16"


def parse_request(issue_body: str) -> str | None:
    """Model id from a `model-request` issue form (the line after the `### Model` heading)."""
    m = re.search(r"###\s*Model[^\n]*\n+\s*(\S+)", issue_body or "")
    if not m:
        return None
    mid = m.group(1).strip().strip("`")
    mid = re.sub(r"^https?://huggingface\.co/", "", mid).strip("/")
    return mid if MODEL_ID.match(mid) else None


def discover(since_days: int = 14, min_downloads: int = 1000, token: str | None = None,
             authors: list[str] | None = None) -> list[tuple[str, str]]:
    """Recent eligible models from watched organisations: [(model_id, reason)]."""
    cutoff = dt.datetime.now(dt.timezone.utc) - dt.timedelta(days=since_days)
    found = []
    for author in authors or WATCHED_AUTHORS:
        q = [("author", author), ("pipeline_tag", "text-generation"), ("sort", "createdAt"),
             ("direction", "-1"), ("limit", "30")] + [("expand[]", e) for e in EXPAND]
        try:
            listing = _get(API, q, token) or []
        except Exception as e:  # one slow or broken org shouldn't stop the weekly scan
            print(f"skipping {author}: {e}")
            continue
        for info in listing:
            created = dt.datetime.fromisoformat(info["createdAt"].replace("Z", "+00:00"))
            if created < cutoff:
                break
            if (info.get("downloads") or 0) < min_downloads:
                continue
            ok, why = eligibility(info)
            if ok:
                found.append((info["id"], why))
    return found
