"""Adapters that turn existing, openly licensed code-mixed datasets into Cases.

Each adapter is a function returning ``list[Case]`` and is registered in
``SOURCES``. Adding a new dataset is a good first contribution: write an
adapter, register it, and add a test with a tiny fixture.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from .metrics import script_cmi
from .schema import Case


@dataclass(frozen=True)
class Source:
    task_id: str
    description: str
    citation: str
    license: str
    url: str
    loader: Callable[[], list[Case]]


def _load(repo: str, config: str | None, split: str):
    from datasets import load_dataset

    return load_dataset(repo, config, split=split) if config else load_dataset(repo, split=split)


# --------------------------------------------------------------------------- COMI-LINGUA

COMI_REPO = "LingoIITGN/COMI-LINGUA"
COMI_CITATION = (
    "Sheth, Beniwal and Singh, COMI-LINGUA: Expert Annotated Large-Scale Dataset for Multitask NLP "
    "in Hindi-English Code-Mixing, arXiv:2503.21670"
)
# COMI-LINGUA's matrix-language-ID split is not used: its test set is 98.9% "Hindi",
# so a model that always answers "Hindi" would score 98.9% accuracy.


def _comi_mt(target: str) -> list[Case]:
    rows = _load(COMI_REPO, "MT", "test")
    if target == "en":
        ref_cols = [c for c in rows.column_names if c.lower().endswith("_en_translation")
                    and c.lower().startswith("annotator")]
        instruction = (
            "Translate the following Hindi-English code-mixed sentence into fluent English. "
            "Reply with only the translation."
        )
        task, tag = "mt-en", "translation-to-english"
    else:
        ref_cols = [c for c in rows.column_names if c.lower().endswith("_rh_translation")
                    and c.lower().startswith("annotator")]
        instruction = (
            "Rewrite the following Hindi-English code-mixed sentence entirely in Hindi, "
            "written in Roman (Latin) script the way people type on WhatsApp. "
            "Reply with only the rewritten sentence."
        )
        task, tag = "mt-romanized", "romanization"
    cases = []
    for i, row in enumerate(rows):
        refs = [str(row[c]).strip() for c in ref_cols if row[c] and str(row[c]).strip()]
        if not refs:
            continue
        text = row["Sentences"]
        cases.append(
            Case(
                id=f"comi-lingua/{task}/{i:05d}",
                task="translation",
                language="hi-en",
                script="mixed",
                instruction=instruction,
                input=text,
                references=refs,
                cmi=script_cmi(text),
                tags=[tag],
                source=COMI_REPO,
            )
        )
    return cases


def comi_mt_en() -> list[Case]:
    return _comi_mt("en")


def comi_mt_romanized() -> list[Case]:
    return _comi_mt("rh")


# --------------------------------------------------------------------------- TanglishSTS

TSTS_REPO = "vishnu-n/TanglishSTS"


def tanglish_sts() -> list[Case]:
    rows = _load(TSTS_REPO, None, "train")
    cases = []
    for i, row in enumerate(rows):
        cases.append(
            Case(
                id=f"tanglish-sts/{i:05d}",
                task="rating",
                language="ta-en",
                script="latin",
                instruction=(
                    "Below are two sentences in Tanglish (Tamil mixed with English, written in "
                    "Roman script). How similar are they in meaning, from 0 (completely "
                    "unrelated) to 5 (same meaning)? Reply with a single integer."
                ),
                input=f"Sentence 1: {row['s1']}\nSentence 2: {row['s2']}",
                gold_rating=float(row["human_score"]),
                scale=(0, 5),
                tags=["semantic-similarity"],
                source=TSTS_REPO,
            )
        )
    return cases


# --------------------------------------------------------------------------- registry

SOURCES: dict[str, Source] = {
    s.task_id: s
    for s in [
        Source("comi-lingua/mt-en", "Hinglish -> English translation (chrF++)",
               COMI_CITATION, "CC-BY-4.0", f"https://hf.co/datasets/{COMI_REPO}", comi_mt_en),
        Source("comi-lingua/mt-romanized", "Hinglish -> romanized Hindi (chrF++)",
               COMI_CITATION, "CC-BY-4.0", f"https://hf.co/datasets/{COMI_REPO}",
               comi_mt_romanized),
        Source("tanglish-sts", "Tanglish semantic similarity, 0-5 (Spearman)",
               "vishnu-n, TanglishSTS (Hugging Face, 2026)", "CC-BY-4.0",
               f"https://hf.co/datasets/{TSTS_REPO}", tanglish_sts),
    ]
}
