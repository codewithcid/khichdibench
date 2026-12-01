"""List COMI-LINGUA translation rows whose references share no Latin-script word with the
source sentence. These are candidates for a human audit (most are fine: annotators often
drop web boilerplate such as "News For ALL"; a few are genuinely misaligned).

    uv run python scripts/flag_comi_references.py --n 50 > docs/audits/comi-mt-en.csv

Fill in the empty `verdict` column with `ok` or `misaligned`.
"""

from __future__ import annotations

import argparse
import csv
import re
import sys

from khichdibench.sources import comi_mt_en

LATIN_WORD = re.compile(r"[A-Za-z]{3,}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=50)
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    w = csv.writer(sys.stdout)
    w.writerow(["id", "input", "reference", "verdict"])
    shown = 0
    for c in comi_mt_en():
        words = {x.lower() for x in LATIN_WORD.findall(c.input)}
        if len(words) < 2:
            continue
        ref_words = {x.lower() for r in c.references or [] for x in LATIN_WORD.findall(r)}
        if words & ref_words:
            continue
        w.writerow([c.id, c.input, (c.references or [""])[0], ""])
        shown += 1
        if shown >= args.n:
            break
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
