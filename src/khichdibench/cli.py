"""Command-line entry point: ``khichdi <command>``."""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

from .cases import is_validated, load_dir
from .metrics import cmi_bucket
from .schema import LANGUAGE_PAIRS
from .sources import SOURCES


def cmd_list(args: argparse.Namespace) -> int:
    print("Dataset-backed tasks:")
    for tid, s in SOURCES.items():
        print(f"  {tid:<26} {s.description}  [{s.license}]")
    rep = load_dir(Path(args.cases))
    by = Counter((c.language, c.task, is_validated(c)) for c in rep.cases)
    print("\nCommunity cases (validated / total):")
    if not by:
        print("  none yet - be the first! See cases/README.md")
    for lang in sorted({k[0] for k in by}):
        for task in sorted({k[1] for k in by if k[0] == lang}):
            v, u = by[(lang, task, True)], by[(lang, task, False)]
            print(f"  community/{lang}/{task:<16} {v} / {v + u}   {LANGUAGE_PAIRS[lang]}")
    return 0


def cmd_validate(args: argparse.Namespace) -> int:
    rep = load_dir(Path(args.cases), include_examples=True)
    for e in rep.errors:
        print(f"ERROR {e}")
    print(f"{len(rep.cases)} valid case(s), {len(rep.errors)} error(s)")
    return 1 if rep.errors else 0


def cmd_stats(args: argparse.Namespace) -> int:
    for tid, s in SOURCES.items():
        if args.tasks and tid not in args.tasks:
            continue
        cases = s.loader()
        buckets = Counter(cmi_bucket(c.cmi) for c in cases)
        cmis = sorted(c.cmi for c in cases if c.cmi is not None)
        med = f"{cmis[len(cmis) // 2]:.1f}" if cmis else "n/a"
        print(f"{tid}: {len(cases)} cases, median CMI {med}, buckets {dict(buckets)}")
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    from .backends import make_backend
    from .runner import build_messages, collect_tasks, evaluate, stable_sample

    tasks = collect_tasks(args.tasks, Path(args.cases), args.include_unvalidated)
    if not tasks:
        print("No tasks selected.", file=sys.stderr)
        return 1
    if args.dry_run:
        print(f"Dry run: {len(tasks)} task(s); no model called")
        for tid, all_cases in tasks.items():
            cases = stable_sample(all_cases, args.limit)
            print(f"\nTask: {tid}")
            print(f"Case count: {len(cases)}")
            if cases:
                print("Rendered prompt:")
                messages = build_messages(cases[0])
                for message in messages:
                    print(f"{message['role']}: {message['content']}")
        return 0
    backend = make_backend(
        args.backend, args.model, base_url=args.base_url, api_key_env=args.api_key_env,
        concurrency=args.concurrency, batch_size=args.batch_size, revision=args.revision,
        dtype=args.dtype, device=args.device,
    )
    meta = {}
    for kv in args.meta or []:
        k, _, v = kv.partition("=")
        meta[k] = int(v) if v.isdigit() else v
    print(f"Evaluating {args.model} ({args.backend}) on {len(tasks)} task(s)")
    evaluate(backend, tasks, Path(args.out), args.limit, meta=meta)
    print(f"Wrote {Path(args.out)}")
    return 0


def cmd_rescore(args: argparse.Namespace) -> int:
    import json

    from .backends import CachedBackend
    from .runner import collect_tasks, evaluate, slug

    out = Path(args.out)
    models = args.model or [json.loads(p.read_text(encoding="utf-8"))["model"]
                            for p in sorted(out.glob("*.json")) if p.name != "all.json"]
    for model in models:
        prev_path = out / f"{slug(model)}.json"
        prev = json.loads(prev_path.read_text(encoding="utf-8")) if prev_path.exists() else {}
        keep = {k: prev[k] for k in ("backend", "revision", "device", "dtype", "base_url",
                                     "params", "requested_in") if k in prev}
        tasks = collect_tasks(list(prev.get("tasks", {})) or None, Path(args.cases))
        print(f"Rescoring {model}")
        # keep the date the model was actually run, not the date it was rescored
        meta = {"date": prev["date"]} if prev.get("date") else None
        evaluate(CachedBackend(model, keep), tasks, out, prev.get("limit"), meta=meta)
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    import json

    from .report import export_json, leaderboard, load_results, update_readme

    results = load_results(Path(args.results))
    md = leaderboard(results)
    if args.write:
        Path(args.write).write_text("# KhichdiBench leaderboard\n\n" + md, encoding="utf-8",
                                    newline="\n")
        print(f"Wrote {args.write}")
    if args.readme:
        changed = update_readme(Path(args.readme), results)
        print(f"{'Updated' if changed else 'Unchanged'} {args.readme}")
    if args.json:
        Path(args.json).write_text(json.dumps(export_json(results), indent=1, ensure_ascii=False)
                                   + "\n", encoding="utf-8", newline="\n")
        print(f"Wrote {args.json}")
    if not (args.write or args.readme or args.json):
        print(md)
    return 0


def cmd_credits(args: argparse.Namespace) -> int:
    from .review import credits_md

    md = credits_md(Path(args.cases))
    if args.write:
        Path(args.write).write_text(md, encoding="utf-8", newline="\n")
        print(f"Wrote {args.write}")
    else:
        print(md)
    return 0


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(prog="khichdi", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("list", help="list tasks and community case counts")
    s.add_argument("--cases", default="cases")
    s.set_defaults(fn=cmd_list)

    s = sub.add_parser("validate", help="check community case files (used by CI)")
    s.add_argument("--cases", default="cases")
    s.set_defaults(fn=cmd_validate)

    s = sub.add_parser("stats", help="show dataset sizes and code-mixing distribution")
    s.add_argument("--tasks", nargs="*")
    s.set_defaults(fn=cmd_stats)

    s = sub.add_parser("run", help="evaluate a model")
    s.add_argument("--backend", choices=["hf", "openai", "oracle"], required=True)
    s.add_argument("--model", required=True)
    s.add_argument("--tasks", nargs="*", help="task ids (default: all)")
    s.add_argument("--limit", type=int, default=500, help="max cases per task (0 = all)")
    s.add_argument("--cases", default="cases")
    s.add_argument("--include-unvalidated", action="store_true",
                   help="also score community cases that lack 2 validators")
    s.add_argument("--out", default="results")
    s.add_argument("--base-url", help="openai backend: e.g. http://localhost:11434/v1")
    s.add_argument("--api-key-env", default="OPENAI_API_KEY")
    s.add_argument("--concurrency", type=int, default=4)
    s.add_argument("--batch-size", type=int, default=16)
    s.add_argument("--revision", help="hf backend: model revision / commit")
    s.add_argument("--dry-run", action="store_true",
                   help=(
                       "print tasks, case counts, and one rendered prompt per task "
                       "without calling a model"
                   ))
    s.add_argument("--meta", action="append", metavar="KEY=VALUE",
                   help="extra fields to store in the result file (repeatable)")
    s.add_argument("--dtype", default="auto",
                   help="hf backend: auto (fp16 on GPU, fp32 on CPU), float32, bfloat16, ...")
    s.add_argument("--device", default="auto", help="hf backend: auto, cpu or cuda")
    s.set_defaults(fn=cmd_run)

    s = sub.add_parser("rescore", help="re-score cached outputs (no model needed)")
    s.add_argument("--model", nargs="*", help="model ids (default: every result in --out)")
    s.add_argument("--out", default="results")
    s.add_argument("--cases", default="cases")
    s.set_defaults(fn=cmd_rescore)

    s = sub.add_parser("report", help="render the leaderboard from results/*.json")
    s.add_argument("--results", default="results")
    s.add_argument("--write", help="write the full Markdown leaderboard to this file")
    s.add_argument("--readme", help="refresh the LEADERBOARD block in this README")
    s.add_argument("--json", help="write the combined results for the Space to this file")
    s.set_defaults(fn=cmd_report)

    s = sub.add_parser("credits", help="list case writers and validators (CONTRIBUTORS.md)")
    s.add_argument("--cases", default="cases")
    s.add_argument("--write", help="write Markdown to this file instead of stdout")
    s.set_defaults(fn=cmd_credits)

    args = p.parse_args(argv)
    if getattr(args, "limit", None) == 0:
        args.limit = None
    return args.fn(args)


if __name__ == "__main__":
    raise SystemExit(main())
