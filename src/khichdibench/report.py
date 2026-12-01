"""Turn results/*.json into a Markdown leaderboard, a README block, and results/all.json."""

from __future__ import annotations

import json
import re
from pathlib import Path

from .metrics import CMI_BUCKETS
from .sources import SOURCES

README_START, README_END = "<!-- LEADERBOARD:START -->", "<!-- LEADERBOARD:END -->"
ROMAN_TASK = "comi-lingua/mt-romanized"  # its "Roman script %" gets its own column
SPACE_URL = "https://huggingface.co/spaces/cidcodes/khichdibench"


def _norm(task: dict) -> float:
    return task["score"] * 100 if task["metric"] == "spearman" else task["score"]


def load_results(results_dir: Path) -> list[dict]:
    out = []
    for p in sorted(results_dir.glob("*.json")):
        if p.name == "all.json":
            continue
        data = json.loads(p.read_text(encoding="utf-8"))
        if "tasks" in data and data.get("backend") != "oracle":
            out.append(data)
    return out


def core_tasks(results: list[dict]) -> list[str]:
    return [t for t in SOURCES if any(t in r["tasks"] for r in results)]


def average(r: dict, core: list[str]) -> float | None:
    if not core or not all(t in r["tasks"] for t in core):
        return None
    return sum(_norm(r["tasks"][t]) for t in core) / len(core)


def run_on(r: dict) -> str:
    if r.get("backend") == "openai":
        return "API"
    dtype = {"float16": "fp16", "bfloat16": "bf16", "float32": "fp32"}.get(r.get("dtype", ""))
    if r.get("device") == "cuda":
        return f"GPU {dtype or 'fp16'}"
    if r.get("device") == "cpu":
        return f"CPU {dtype or 'fp32'}"
    return "—"


def ranked(results: list[dict]) -> list[dict]:
    core = core_tasks(results)
    return sorted(results, key=lambda r: (-(average(r, core) if average(r, core) is not None
                                            else -1), r["model"]))


def _table(results: list[dict], short_headers: bool = False) -> list[str]:
    core = core_tasks(results)
    extra = sorted({t for r in results for t in r["tasks"]} - set(core))
    cols = core + extra

    def head(t: str) -> str:
        name = t.split("/")[-1] if short_headers else t
        metric = _metric(results, t)
        return f"{name}<br><sub>{'Spearman ×100' if metric == 'spearman' else metric}</sub>"

    roman = any("roman_share" in r["tasks"].get(ROMAN_TASK, {}) for r in results)
    hdr = ["#", "Model", "Avg"] + [head(t) for t in cols]
    hdr += ["Roman script<br><sub>% of answers</sub>"] if roman else []
    hdr += ["Run on"]
    lines = ["| " + " | ".join(hdr) + " |", "|" + "---|" * len(hdr)]
    for i, r in enumerate(ranked(results), 1):
        a = average(r, core)
        cells = [str(i), f"`{r['model']}`", f"**{a:.1f}**" if a is not None else "—"]
        for t in cols:
            task = r["tasks"].get(t)
            if not task:
                cells.append("—")
            else:
                mark = "†" if task.get("distinct") == 1 else ""
                cells.append(f"{_norm(task):.1f}{mark}")
        if roman:
            share = r["tasks"].get(ROMAN_TASK, {}).get("roman_share")
            cells.append(f"{share:.0f}%" if share is not None else "—")
        cells.append(run_on(r))
        lines.append("| " + " | ".join(cells) + " |")
    return lines


NOTES = [
    "All scores are on a 0-100 scale (Spearman's rho is multiplied by 100). "
    "Avg covers the dataset-backed tasks only.",
    "",
    "Roman script = share of romanized-Hindi answers written entirely in Roman script, which is "
    "what the task asks for. The rest contain Devanagari (or are empty).",
    "",
    "† The model gave every item the same rating, so the correlation is undefined "
    "and reported as 0.",
]


def leaderboard(results: list[dict]) -> str:
    if not results:
        return "_No results yet._\n"
    lines = _table(results) + ["", *NOTES, "", *mixing_table(ranked(results))]
    return "\n".join(lines) + "\n"


def readme_block(results: list[dict]) -> str:
    """The compact table kept between the LEADERBOARD markers in README.md."""
    limits = {r.get("limit") for r in results}
    n = (f"{next(iter(limits))} cases per task" if len(limits) == 1 and None not in limits
         else "case counts vary by model")
    lines = [f"Live, sortable version: **[KhichdiBench on Hugging Face Spaces]({SPACE_URL})**. "
             f"Zero-shot, greedy decoding, {n}.", ""]
    lines += _table(results, short_headers=True)
    lines += ["", "**Roman script** = share of romanized-Hindi answers written entirely in Roman "
              "script, which is what the task asks for. The rest contain Devanagari (or are "
              "empty).", "",
              "† Gave every pair the same rating, so the correlation is undefined and reported "
              "as 0.", "",
              "**Missing a model?** [Request it](https://github.com/codewithcid/khichdibench/issues/"
              "new?template=model-request.yml): open models up to 3B parameters are evaluated "
              "automatically on free CI runners. For bigger models, run them yourself and open a "
              "PR with `results/<model>.json`."]
    return "\n".join(lines)


def update_readme(path: Path, results: list[dict]) -> bool:
    text = path.read_text(encoding="utf-8")
    pat = re.compile(re.escape(README_START) + r".*?" + re.escape(README_END), re.S)
    if not pat.search(text):
        raise ValueError(f"{path} has no {README_START} ... {README_END} block")
    new = pat.sub(lambda _: f"{README_START}\n{readme_block(results)}\n{README_END}", text)
    if new != text:
        path.write_text(new, encoding="utf-8", newline="\n")
    return new != text


def export_json(results: list[dict]) -> dict:
    """Everything the Space needs, in one file it can fetch from GitHub."""
    core = core_tasks(results)
    rows = []
    for r in ranked(results):
        rows.append({
            "model": r["model"], "avg": average(r, core), "run_on": run_on(r),
            "params": r.get("params"), "date": r.get("date"), "revision": r.get("revision"),
            "requested_in": r.get("requested_in"),
            "tasks": {t: {"metric": v["metric"], "score": round(_norm(v), 2), "n": v["n"],
                          "distinct": v.get("distinct"), "roman_share": v.get("roman_share"),
                          "by_cmi": {b: x["score"] for b, x in v.get("by_cmi", {}).items()}}
                      for t, v in r["tasks"].items()},
        })
    return {"core_tasks": core,
            "tasks": {t: {"description": SOURCES[t].description, "url": SOURCES[t].url,
                          "license": SOURCES[t].license} for t in core},
            "cmi_buckets": [[b, lo, min(hi, 100)] for b, lo, hi in CMI_BUCKETS],
            "models": rows}


def _metric(results: list[dict], tid: str) -> str:
    for r in results:
        if tid in r["tasks"]:
            return r["tasks"][tid]["metric"]
    return ""


def mixing_table(results: list[dict]) -> list[str]:
    """Scores split by how heavily each input is code-mixed (CMI bucket)."""
    tids = [t for t in SOURCES if any(r["tasks"].get(t, {}).get("by_cmi") for r in results)]
    if not tids:
        return []
    buckets = [b for b, _, _ in CMI_BUCKETS]
    out = ["### Score by amount of code-mixing", "",
           "CMI = Code-Mixing Index (0 = one language, higher = more mixed). "
           "Buckets: " + ", ".join(f"{b} [{lo:g}, {min(hi, 100):g})" for b, lo, hi in CMI_BUCKETS)
           + ".", ""]
    head = ["Model"] + [f"{t} · {b}" for t in tids for b in buckets]
    out += ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for r in results:
        cells = [f"`{r['model']}`"]
        for t in tids:
            by = r["tasks"].get(t, {}).get("by_cmi", {})
            for b in buckets:
                cells.append(f"{by[b]['score']:.1f}" if b in by else "—")
        out.append("| " + " | ".join(cells) + " |")
    counts = {}
    for r in results:
        for t in tids:
            for b in buckets:
                n = r["tasks"].get(t, {}).get("by_cmi", {}).get(b, {}).get("n")
                if n:
                    counts[(t, b)] = n
    if counts:
        out += ["", "Cases per bucket: " + ", ".join(
            f"{t} · {b} = {n}" for (t, b), n in sorted(counts.items())) + "."]
    return out
