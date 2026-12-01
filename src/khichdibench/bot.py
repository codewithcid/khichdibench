"""The leaderboard bot behind .github/workflows/evaluate.yml.

The queue is GitHub issues labeled ``model-request``: opened by people through the issue form,
or by the weekly ``discover`` scan. Each workflow run:

1. ``pick``: takes the oldest open request, rejects it with a reason if the model can't run
   on a free CPU runner, otherwise marks it ``evaluating`` and hands the model to the next job;
2. the eval job runs ``khichdi run`` with no write access and no secrets;
3. ``done`` / ``failed``: reports back on the issue after the result is committed.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from .hub import discover, dtype_for, eligibility, model_info, params, parse_request
from .review import GitHub
from .runner import slug

LABEL = "model-request"
REPO_URL = "https://github.com/codewithcid/khichdibench"


def run_url() -> str:
    server = os.environ.get("GITHUB_SERVER_URL", "https://github.com")
    return f"{server}/{os.environ.get('GITHUB_REPOSITORY', '')}/actions/runs/" \
           f"{os.environ.get('GITHUB_RUN_ID', '')}"


def _job(info: dict, issue: int | None) -> dict:
    return {"model": info["id"], "slug": slug(info["id"]), "issue": issue or "",
            "dtype": dtype_for(info), "params": params(info) or "",
            "revision": info.get("sha") or ""}


def pick(gh: GitHub, results: Path, lookup=model_info, max_issues: int = 10) -> dict | None:
    issues = gh.pages(f"/repos/{gh.repo}/issues", {"labels": LABEL, "state": "open",
                                                   "sort": "created", "direction": "asc"})
    for issue in issues[:max_issues]:
        n = issue["number"]
        labels = {lbl["name"] for lbl in issue.get("labels") or []}
        if "pull_request" in issue or labels & {"evaluating", "eval-failed"}:
            continue
        mid = parse_request(issue.get("body") or "")
        if not mid:
            gh.comment(n, "I couldn't find a model id in this request. Please open a new one "
                          "with the **Request a model** form and put an id like "
                          "`Qwen/Qwen3-1.7B` in the Model field.")
            gh.label(n, "not-eligible")
            gh.close(n)
            continue
        info = lookup(mid)
        if info and (results / f"{slug(info['id'])}.json").exists():
            gh.comment(n, f"`{info['id']}` is already on the leaderboard: "
                          f"{REPO_URL}#leaderboard")
            gh.label(n, "evaluated")
            gh.close(n)
            continue
        ok, why = eligibility(info)
        if not ok:
            gh.comment(n, f"Sorry, `{mid}` can't be evaluated automatically: {why}.\n\n"
                          "Automatic runs use a free CPU runner, so models must be open "
                          "(ungated), at most 3.2B parameters, stored as safetensors, runnable "
                          "without `trust_remote_code`, and have a chat template.")
            gh.label(n, "not-eligible")
            gh.close(n)
            continue
        gh.label(n, "evaluating")
        gh.comment(n, f"Evaluating `{info['id']}` ({why}) on a free CPU runner. This usually "
                      f"takes 1-4 hours. Progress: {run_url()}")
        return _job(info, n)
    return None


def scores_comment(result: dict, all_json: dict) -> str:
    rank = next((i for i, m in enumerate(all_json["models"], 1) if m["model"] == result["model"]),
                None)
    row = next((m for m in all_json["models"] if m["model"] == result["model"]), {})
    lines = [f"`{result['model']}` is on the leaderboard"
             + (f" at **#{rank} of {len(all_json['models'])}**" if rank else "")
             + (f" with an average of **{row['avg']:.1f}**." if row.get("avg") is not None
                else "."), "", "| Task | Metric | Score |", "|---|---|---|"]
    for t, v in row.get("tasks", {}).items():
        mark = " †" if v.get("distinct") == 1 else ""
        lines.append(f"| {t} | {v['metric']} | {v['score']:.1f}{mark} |")
    lines += ["", f"Full table: {REPO_URL}#leaderboard. Thanks for the request!"]
    return "\n".join(lines)


def open_discovered(gh: GitHub, results: Path, found: list[tuple[str, str]],
                    limit: int = 5) -> list[str]:
    """Open a request issue for each newly found model that has no result or issue yet."""
    existing = {i["title"] for i in gh.pages(f"/repos/{gh.repo}/issues",
                                             {"labels": LABEL, "state": "all"})}
    opened = []
    for mid, why in found:
        title = f"Evaluate {mid}"
        if title in existing or (results / f"{slug(mid)}.json").exists():
            continue
        gh.send("POST", f"/repos/{gh.repo}/issues", {
            "title": title, "labels": [LABEL, "auto-discovered"],
            "body": f"### Model\n\n{mid}\n\n### Why\n\nFound by the weekly scan of new releases "
                    f"from watched organisations ({why}).",
        })
        opened.append(mid)
        if len(opened) >= limit:
            break
    return opened


def _outputs(job: dict | None) -> None:
    path = os.environ.get("GITHUB_OUTPUT")
    lines = [f"{k}={v}" for k, v in (job or {}).items()] + [f"found={'true' if job else 'false'}"]
    if path:
        with open(path, "a", encoding="utf-8") as fh:
            fh.write("\n".join(lines) + "\n")
    print("\n".join(lines))


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(prog="python -m khichdibench.bot")
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("pick")
    s.add_argument("--model", help="evaluate this model directly (manual dispatch)")
    sub.add_parser("discover")
    s = sub.add_parser("done")
    s.add_argument("--issue", type=int, required=True)
    s.add_argument("--slug", required=True)
    s = sub.add_parser("failed")
    s.add_argument("--issue", type=int, required=True)
    args = p.parse_args(argv)

    results = Path("results")
    gh = GitHub(os.environ["GITHUB_REPOSITORY"], os.environ["GITHUB_TOKEN"])
    if args.cmd == "pick":
        if args.model:
            info = model_info(args.model)
            ok, why = eligibility(info)
            print(why)
            _outputs(_job(info, None) if ok else None)
        else:
            _outputs(pick(gh, results))
    elif args.cmd == "discover":
        found = discover()
        print("eligible:", found)
        print("opened:", open_discovered(gh, results, found))
    elif args.cmd == "done":
        result = json.loads((results / f"{args.slug}.json").read_text(encoding="utf-8"))
        all_json = json.loads((results / "all.json").read_text(encoding="utf-8"))
        gh.comment(args.issue, scores_comment(result, all_json))
        gh.unlabel(args.issue, "evaluating")
        gh.label(args.issue, "evaluated")
        gh.close(args.issue)
    elif args.cmd == "failed":
        gh.comment(args.issue, f"The evaluation failed or ran out of time: {run_url()}\n\n"
                               "A maintainer will take a look. Progress is cached, so re-running "
                               "picks up where it stopped.")
        gh.unlabel(args.issue, "evaluating")
        gh.label(args.issue, "eval-failed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
