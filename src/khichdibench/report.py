"""Turn results/*.json into a Markdown leaderboard."""

from __future__ import annotations

import json
from pathlib import Path

from .metrics import CMI_BUCKETS
from .sources import SOURCES


def _norm(task: dict) -> float:
    return task["score"] * 100 if task["metric"] == "spearman" else task["score"]


def load_results(results_dir: Path) -> list[dict]:
    out = []
    for p in sorted(results_dir.glob("*.json")):
        data = json.loads(p.read_text(encoding="utf-8"))
        if "tasks" in data and data.get("backend") != "oracle":
            out.append(data)
    return out


def leaderboard(results: list[dict]) -> str:
    if not results:
        return "_No results yet._\n"
    core = [t for t in SOURCES if any(t in r["tasks"] for r in results)]
    extra = sorted({t for r in results for t in r["tasks"]} - set(core))
    cols = core + extra

    def avg(r: dict) -> float | None:
        if not core or not all(t in r["tasks"] for t in core):
            return None
        return sum(_norm(r["tasks"][t]) for t in core) / len(core)

    rows = sorted(results, key=lambda r: -(avg(r) if avg(r) is not None else -1))
    head = ["#", "Model", "Avg"] + [f"{t}<br><sub>{_metric(results, t)}</sub>" for t in cols]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for i, r in enumerate(rows, 1):
        a = avg(r)
        cells = [str(i), f"`{r['model']}`", f"**{a:.1f}**" if a is not None else "—"]
        for t in cols:
            task = r["tasks"].get(t)
            if not task:
                cells.append("—")
            else:
                mark = "†" if task.get("distinct") == 1 else ""
                cells.append(f"{_norm(task):.1f}{mark}")
        lines.append("| " + " | ".join(cells) + " |")

    lines += ["", "All scores are on a 0-100 scale (Spearman's rho is multiplied by 100). "
              "Avg covers the dataset-backed tasks only.",
              "",
              "† The model gave every item the same rating, so the correlation is undefined "
              "and reported as 0."]
    lines += ["", *mixing_table(rows)]
    return "\n".join(lines) + "\n"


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
