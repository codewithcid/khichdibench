"""Run a backend over the suite, cache raw outputs, and score them."""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path

from . import __version__
from .backends import Backend, Request
from .cases import is_validated, load_dir
from .metrics import (
    chrf_pp,
    clean_translation,
    cmi_bucket,
    cut_at_eos,
    is_roman_script,
    parse_choice,
    parse_rating,
    spearman,
)
from .schema import Case
from .sources import SOURCES

MAX_NEW_TOKENS = {"classification": 16, "rating": 8, "translation": 160}
METRIC = {"classification": "accuracy", "translation": "chrf++", "rating": "spearman"}


def slug(s: str) -> str:
    return re.sub(r"[^a-zA-Z0-9._-]+", "__", s).strip("_")


def stable_sample(cases: list[Case], limit: int | None) -> list[Case]:
    """Deterministic, order-independent subset: the same cases on every machine."""
    ordered = sorted(cases, key=lambda c: hashlib.sha1(c.id.encode()).hexdigest())
    return ordered if not limit or limit >= len(ordered) else ordered[:limit]


def build_messages(case: Case) -> list[dict[str, str]]:
    return [{"role": "user", "content": f"{case.instruction}\n\n{case.input}"}]


def collect_tasks(
    task_ids: list[str] | None,
    cases_dir: Path | None,
    include_unvalidated: bool = False,
) -> dict[str, list[Case]]:
    tasks: dict[str, list[Case]] = {}
    for tid, src in SOURCES.items():
        if task_ids and tid not in task_ids:
            continue
        tasks[tid] = src.loader()
    if cases_dir and cases_dir.exists():
        rep = load_dir(cases_dir)
        if rep.errors:
            raise ValueError("invalid community cases:\n" + "\n".join(rep.errors))
        grouped: dict[str, list[Case]] = defaultdict(list)
        for c in rep.cases:
            if include_unvalidated or is_validated(c):
                grouped[f"community/{c.language}/{c.task}"].append(c)
        for tid, cs in grouped.items():
            if not task_ids or tid in task_ids:
                tasks[tid] = cs
    return tasks


def _load_cache(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rec = json.loads(line)
            out[rec["id"]] = rec["output"]
    return out


def run_task(backend: Backend, cases: list[Case], cache_path: Path,
             chunk: int = 64, log=print) -> dict[str, str]:
    cache = _load_cache(cache_path)
    todo = [c for c in cases if c.id not in cache]
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with cache_path.open("a", encoding="utf-8") as fh:
        for i in range(0, len(todo), chunk):
            batch = todo[i:i + chunk]
            reqs = [Request(c, build_messages(c), MAX_NEW_TOKENS[c.task],
                            first_line_only=c.task == "translation") for c in batch]
            for c, out in zip(batch, backend.generate(reqs), strict=True):
                cache[c.id] = out
                fh.write(json.dumps({"id": c.id, "output": out}, ensure_ascii=False) + "\n")
            fh.flush()
            log(f"    {min(i + chunk, len(todo))}/{len(todo)}")
    return cache


def score_task(cases: list[Case], outputs: dict[str, str]) -> dict:
    kind = cases[0].task
    outputs = {k: cut_at_eos(v) for k, v in outputs.items()}
    per_case: list[tuple[Case, float | None]] = []
    unparsed = 0
    if kind == "classification":
        for c in cases:
            pred = parse_choice(outputs.get(c.id, ""), c.choices or [])
            unparsed += pred is None
            per_case.append((c, 1.0 if pred == c.answer else 0.0))
    elif kind == "translation":
        roman = 0
        for c in cases:
            hyp = clean_translation(outputs.get(c.id, ""))
            unparsed += not hyp
            roman += is_roman_script(hyp)
            per_case.append((c, chrf_pp(hyp, c.references or [])))
    else:
        golds, preds = [], []
        for c in cases:
            p = parse_rating(outputs.get(c.id, ""), c.scale or (0, 5))
            if p is None:
                unparsed += 1
                lo, hi = c.scale or (0, 5)
                p = (lo + hi) / 2  # unparsed answers get the scale midpoint
            golds.append(float(c.gold_rating or 0))
            preds.append(p)
        rho = spearman(preds, golds)
        # A model that gives every pair the same rating has an undefined correlation,
        # reported as 0; `distinct` makes that visible on the leaderboard.
        return {"metric": "spearman", "score": round(rho, 4), "n": len(cases),
                "unparsed": unparsed, "distinct": len(set(preds)), "by_cmi": {}}

    def mean(xs: list[float]) -> float:
        return sum(xs) / len(xs) if xs else 0.0

    scores = [s for _, s in per_case if s is not None]
    by_bucket: dict[str, list[float]] = defaultdict(list)
    for c, s in per_case:
        b = cmi_bucket(c.cmi)
        if b and s is not None:
            by_bucket[b].append(s)
    scale = 100.0 if kind == "classification" else 1.0
    result = {
        "metric": METRIC[kind],
        "score": round(mean(scores) * scale, 2),
        "n": len(cases),
        "unparsed": unparsed,
        "by_cmi": {b: {"score": round(mean(v) * scale, 2), "n": len(v)}
                   for b, v in sorted(by_bucket.items())},
    }
    if kind == "translation":
        # % of answers written entirely in Roman script: the point of romanization tasks.
        result["roman_share"] = round(100 * roman / len(cases), 1)
    return result


def evaluate(backend: Backend, tasks: dict[str, list[Case]], out_dir: Path,
             limit: int | None, log=print, meta: dict | None = None) -> dict:
    model_slug = slug(backend.model)
    result = {
        "model": backend.model,
        **backend.info(),
        "khichdibench_version": __version__,
        "date": dt.date.today().isoformat(),
        "limit": limit,
        **(meta or {}),
        "tasks": {},
    }
    for tid, all_cases in tasks.items():
        cases = stable_sample(all_cases, limit)
        if not cases:
            continue
        log(f"  {tid}: {len(cases)} cases")
        cache = run_task(backend, cases, out_dir / "raw" / model_slug / f"{slug(tid)}.jsonl",
                         log=log)
        result["tasks"][tid] = score_task(cases, cache)
        log(f"  {tid}: {result['tasks'][tid]['metric']} = {result['tasks'][tid]['score']}")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{model_slug}.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return result
