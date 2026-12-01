"""Community review: who validated which cases.

A validator is a GitHub user who approved the pull request that added or changed a case
file, or who commented ``/validate`` on that pull request after it was merged. Nobody types
validator names by hand:

* ``guard``  (CI, on every pull request) fails if a PR adds names to ``validators:``, or if a
  new case file's ``author`` isn't the person opening the PR.
* ``record`` (GitHub Action, after a merge or a ``/validate`` comment) reads the approvals from
  the GitHub API and writes them into the merged files as a file-level ``validators:`` list.

The pure functions here are unit-tested; the GitHub calls are a thin layer on top.
"""

from __future__ import annotations

import argparse
import datetime as dt
import os
import re
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

import yaml

MIN_ACCOUNT_AGE_DAYS = 30
CASE_FILE = re.compile(r"^cases/(?!_examples/)[a-z]{2}-en/[^/]+\.ya?ml$")


# ---------------------------------------------------------------- pure helpers


def file_validators(doc: dict) -> set[str]:
    """Every handle named as a validator in a parsed case file (file-level and per case)."""
    out = {str(v).lower() for v in doc.get("validators") or []}
    for c in doc.get("cases") or []:
        if isinstance(c, dict):
            out |= {str(v).lower() for v in c.get("validators") or []}
    return out


def approvers(reviews: list[dict]) -> list[str]:
    """Users whose latest decisive review is APPROVED. Plain comments don't change a decision."""
    state: dict[str, str] = {}
    for r in reviews:  # the API returns reviews oldest first
        s = r.get("state")
        login = (r.get("user") or {}).get("login")
        if login and s in ("APPROVED", "CHANGES_REQUESTED", "DISMISSED"):
            state[login] = s
    return [u for u, s in state.items() if s == "APPROVED"]


@dataclass
class Candidate:
    login: str
    type: str = "User"
    created_at: str = "2000-01-01T00:00:00Z"


def screen(candidates: list[Candidate], excluded: set[str], now: dt.datetime
           ) -> tuple[list[str], dict[str, str]]:
    """Split candidates into accepted handles and {handle: reason} rejections."""
    ok: list[str] = []
    rejected: dict[str, str] = {}
    for c in candidates:
        login = c.login.lower()
        created = dt.datetime.fromisoformat(c.created_at.replace("Z", "+00:00"))
        if login in excluded:
            rejected[c.login] = "authors can't validate their own cases"
        elif c.type != "User" or login.endswith("[bot]"):
            rejected[c.login] = "bots can't validate"
        elif (now - created).days < MIN_ACCOUNT_AGE_DAYS:
            rejected[c.login] = f"account is younger than {MIN_ACCOUNT_AGE_DAYS} days"
        elif login not in ok:
            ok.append(login)
    return ok, rejected


def set_file_keys(text: str, values: dict) -> str:
    """Set top-level scalar/list keys in a case file without disturbing anything else.

    Existing ``key:`` lines (with a flow list or an indented block list below) are replaced
    in place; missing keys are inserted just before ``cases:``.
    """
    lines = text.splitlines()
    for key, value in values.items():
        rendered = f"{key}: {_flow(value)}"
        idx = next((i for i, ln in enumerate(lines) if re.match(rf"^{key}\s*:", ln)), None)
        if idx is not None:
            end = idx + 1
            while end < len(lines) and re.match(r"^\s+-\s", lines[end]):  # block-list items
                end += 1
            lines[idx:end] = [rendered]
        else:
            at = next((i for i, ln in enumerate(lines) if re.match(r"^cases\s*:", ln)), len(lines))
            lines.insert(at, rendered)
    return "\n".join(lines) + "\n"


def _flow(value) -> str:
    if isinstance(value, list):
        return "[" + ", ".join(_scalar(str(v)) for v in value) + "]"
    return str(value)


def _scalar(s: str) -> str:
    """Quote strings YAML would read as something else (handles like `yes`, `null`, `1234`)."""
    try:
        plain_ok = yaml.safe_load(f"[{s}]") == [s]
    except yaml.YAMLError:
        plain_ok = False
    return s if plain_ok else '"' + s.replace("\\", "\\\\").replace('"', '\\"') + '"'


def stamp(text: str, new_validators: list[str], pr: int) -> tuple[str, list[str]]:
    """Add validators (never the file's author) and the PR number to a case file's text."""
    doc = yaml.safe_load(text) or {}
    author = str(doc.get("author", "")).lower()
    current = [str(v).lower() for v in doc.get("validators") or []]
    merged = list(current)
    for v in (v.lower() for v in new_validators):
        if v not in merged and v != author:
            merged.append(v)
    values = {"validators": merged}
    if "pr" not in doc:
        values["pr"] = pr
    out = set_file_keys(text, values)
    check = yaml.safe_load(out)
    assert [str(v).lower() for v in check["validators"]] == merged, "stamp round-trip failed"
    assert check["cases"] == doc["cases"], "stamp changed the cases"
    return out, merged


@dataclass
class GuardReport:
    errors: list[str] = field(default_factory=list)


def guard(changes: list[tuple[str, str | None, str | None]], pr_author: str) -> GuardReport:
    """``changes`` = [(path, base_text_or_None, head_text_or_None)] for changed case files."""
    rep = GuardReport()
    for path, base, head in changes:
        if head is None:
            continue
        try:
            head_doc = yaml.safe_load(head) or {}
            base_doc = (yaml.safe_load(base) or {}) if base else {}
        except yaml.YAMLError:
            continue  # `khichdi validate` reports YAML errors
        if not isinstance(head_doc, dict) or not isinstance(base_doc, dict):
            continue
        added = file_validators(head_doc) - file_validators(base_doc)
        if added:
            rep.errors.append(
                f"{path}: don't add validators by hand ({', '.join(sorted(added))}). Ask "
                "native speakers to approve this PR; they're recorded automatically on merge.")
        if head_doc.get("pr") != base_doc.get("pr"):
            rep.errors.append(f"{path}: 'pr' is set automatically; please remove it")
        if base is None and str(head_doc.get("author", "")).lower() != pr_author.lower():
            rep.errors.append(
                f"{path}: author is {head_doc.get('author')!r} but this PR is by "
                f"{pr_author!r}. New case files must be submitted by their author.")
    return rep


def summary(results: list[tuple[str, int, list[str]]], rejected: dict[str, str],
            min_validators: int) -> str:
    lines = ["**Validators recorded** :white_check_mark:", ""]
    for path, n, vals in results:
        who = ", ".join(f"@{v}" for v in vals) or "none yet"
        status = ("counts on the leaderboard" if len(vals) >= min_validators else
                  f"needs {min_validators - len(vals)} more: native speakers can comment "
                  "`/validate` on this PR")
        lines.append(f"- `{path}`: {n} case(s), validators {len(vals)}/{min_validators} "
                     f"({who}), {status}")
    for login, why in rejected.items():
        lines.append(f"- not recorded: {login} ({why})")
    return "\n".join(lines) + "\n"


REPO_URL = "https://github.com/codewithcid/khichdibench"


def credits_md(cases_dir: Path) -> str:
    """CONTRIBUTORS.md: who wrote and validated cases, and which files still need reviewers."""
    from .cases import MIN_VALIDATORS, is_validated, load_dir
    from .schema import LANGUAGE_PAIRS

    rep = load_dir(cases_dir)
    people: dict[str, dict] = {}

    def person(h: str) -> dict:
        return people.setdefault(h.lower(), {"wrote": 0, "validated": 0, "langs": set()})

    files: dict[str, dict] = {}
    for c in rep.cases:
        a = person(c.author or "unknown")
        a["wrote"] += 1
        a["langs"].add(c.language)
        for v in c.validators:
            p = person(v)
            p["validated"] += 1
            p["langs"].add(c.language)
        _, lang, stem, _ = c.id.split("/", 3)
        f = files.setdefault((lang, stem), {"n": 0, "ok": 0, "lang": lang,
                                            "vals": len(c.validators), "path": "", "pr": None})
        f["n"] += 1
        f["ok"] += is_validated(c)
    for path in sorted(cases_dir.rglob("*.y*ml")):
        key = (path.parent.name, path.stem.lower())
        if key in files:
            doc = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
            files[key]["path"] = path.relative_to(cases_dir.parent).as_posix()
            files[key]["pr"] = doc.get("pr")

    out = ["# Contributors", "",
           "Generated by `khichdi credits` from the case files; updated automatically when a "
           "case PR is merged. Code contributors are on the "
           f"[contributors graph]({REPO_URL}/graphs/contributors).", ""]
    if not people:
        out += ["No community cases yet. Yours could be the first: see "
                "[cases/README.md](cases/README.md).", ""]
    else:
        out += ["| Contributor | Cases written | Cases validated | Languages |",
                "|---|---|---|---|"]
        for h, p in sorted(people.items(), key=lambda kv: (-kv[1]["wrote"] - kv[1]["validated"],
                                                           kv[0])):
            out.append(f"| [@{h}](https://github.com/{h}) | {p['wrote']} | {p['validated']} | "
                       f"{', '.join(sorted(p['langs']))} |")
        out.append("")
    waiting = {k: v for k, v in files.items() if v["ok"] < v["n"]}
    out += ["## Waiting for validators", ""]
    if not waiting:
        out += ["Nothing right now.", ""]
    else:
        out += [f"Each case needs {MIN_VALIDATORS} native speakers (not the author) to confirm "
                "it. Read the file; if the answers look right, comment `/validate` on its PR. "
                "If one looks wrong, say which on the PR or open an issue.", "",
                "| File | Language | Cases | Validators | Review on |", "|---|---|---|---|---|"]
        for _, v in sorted(waiting.items()):
            pr = f"[#{v['pr']}]({REPO_URL}/pull/{v['pr']})" if v["pr"] else "—"
            out.append(f"| [`{v['path']}`]({REPO_URL}/blob/main/{v['path']}) | "
                       f"{LANGUAGE_PAIRS.get(v['lang'], v['lang'])} | {v['n']} | "
                       f"{v['vals']}/{MIN_VALIDATORS} | {pr} |")
        out.append("")
    return "\n".join(out)


# ---------------------------------------------------------------- GitHub glue


class GitHub:
    def __init__(self, repo: str, token: str):
        import httpx

        self.repo = repo
        self.http = httpx.Client(base_url="https://api.github.com", timeout=30, headers={
            "Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json"})

    def get(self, path: str) -> dict:
        r = self.http.get(path)
        r.raise_for_status()
        return r.json()

    def send(self, method: str, path: str, body: dict) -> dict:
        r = self.http.request(method, path, json=body)
        r.raise_for_status()
        return r.json() if r.content else {}

    def comment(self, number: int, body: str) -> None:
        self.send("POST", f"/repos/{self.repo}/issues/{number}/comments", {"body": body})

    def label(self, number: int, *names: str) -> None:
        self.send("POST", f"/repos/{self.repo}/issues/{number}/labels", {"labels": list(names)})

    def unlabel(self, number: int, name: str) -> None:
        r = self.http.delete(f"/repos/{self.repo}/issues/{number}/labels/{name}")
        if r.status_code not in (200, 404):
            r.raise_for_status()

    def close(self, number: int) -> None:
        self.send("PATCH", f"/repos/{self.repo}/issues/{number}", {"state": "closed"})

    def pages(self, path: str, params: dict | None = None) -> list[dict]:
        out, page = [], 1
        while True:
            r = self.http.get(path, params={**(params or {}), "per_page": 100, "page": page})
            r.raise_for_status()
            batch = r.json()
            out += batch
            if len(batch) < 100:
                return out
            page += 1

    def candidate(self, login: str) -> Candidate:
        u = self.get(f"/users/{login}")
        return Candidate(u["login"], u.get("type", "User"), u["created_at"])


def record(gh: GitHub, pr_number: int, root: Path, commenter: str | None,
           now: dt.datetime) -> str:
    from .cases import MIN_VALIDATORS

    pr = gh.get(f"/repos/{gh.repo}/pulls/{pr_number}")
    if not pr.get("merged"):
        return ("`/validate` works on merged PRs. On an open PR, please leave an **Approve** "
                "review instead (Files changed → Review changes → Approve).\n")
    files = [f["filename"] for f in gh.pages(f"/repos/{gh.repo}/pulls/{pr_number}/files")
             if f["status"] != "removed" and CASE_FILE.match(f["filename"])]
    files = [f for f in files if (root / f).exists()]
    if not files:
        return ""
    logins = [commenter] if commenter else approvers(
        gh.pages(f"/repos/{gh.repo}/pulls/{pr_number}/reviews"))
    excluded = {pr["user"]["login"].lower()}
    for f in files:
        excluded.add(str((yaml.safe_load((root / f).read_text(encoding="utf-8")) or {})
                         .get("author", "")).lower())
    ok, rejected = screen([gh.candidate(u) for u in logins], excluded, now)
    results = []
    for f in files:
        path = root / f
        text = path.read_text(encoding="utf-8")
        new_text, vals = stamp(text, ok, pr_number)
        if new_text != text:
            path.write_text(new_text, encoding="utf-8", newline="\n")
        n = len((yaml.safe_load(new_text) or {}).get("cases") or [])
        results.append((f, n, vals))
    return summary(results, rejected, MIN_VALIDATORS)


def _git_show(ref: str, path: str) -> str | None:
    r = subprocess.run(["git", "show", f"{ref}:{path}"], capture_output=True, text=True,
                       encoding="utf-8")
    return r.stdout if r.returncode == 0 else None


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(prog="python -m khichdibench.review")
    sub = p.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("guard", help="CI: reject hand-edited validators")
    g.add_argument("--base", required=True, help="git ref of the target branch")
    g.add_argument("--pr-author", required=True)
    r = sub.add_parser("record", help="Action: write approvals into merged case files")
    r.add_argument("--pr", type=int, required=True)
    r.add_argument("--commenter", help="record only this user (a /validate comment)")
    r.add_argument("--summary", help="write the PR comment to this file")
    args = p.parse_args(argv)

    if args.cmd == "guard":
        names = subprocess.run(["git", "diff", "--name-only", f"{args.base}...HEAD"],
                               capture_output=True, text=True, check=True).stdout.split()
        changes = [(n, _git_show(args.base, n), _git_show("HEAD", n))
                   for n in names if CASE_FILE.match(n)]
        rep = guard(changes, args.pr_author)
        for e in rep.errors:
            print(f"ERROR {e}")
        print(f"checked {len(changes)} case file(s), {len(rep.errors)} problem(s)")
        return 1 if rep.errors else 0

    gh = GitHub(os.environ["GITHUB_REPOSITORY"], os.environ["GITHUB_TOKEN"])
    text = record(gh, args.pr, Path("."), args.commenter, dt.datetime.now(dt.timezone.utc))
    if args.summary:
        Path(args.summary).write_text(text, encoding="utf-8")
    print(text or "no case files in this PR")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
