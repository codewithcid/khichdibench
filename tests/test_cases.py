from pathlib import Path

import pytest
from pydantic import ValidationError

from khichdibench.cases import is_validated, load_dir, load_file
from khichdibench.schema import Case

REPO = Path(__file__).resolve().parents[1]


def write(tmp_path: Path, lang: str, name: str, text: str) -> Path:
    d = tmp_path / lang
    d.mkdir(parents=True, exist_ok=True)
    p = d / name
    p.write_text(text, encoding="utf-8")
    return p


GOOD = """
author: alice
language: ml-en
script: latin
cases:
  - id: "001"
    task: classification
    instruction: "Positive or negative? One word."
    input: "padam kollam, climax adipoli"
    choices: [positive, negative]
    answer: positive
    validators: [bob, carol]
  - id: "002"
    task: translation
    instruction: "Translate to English."
    input: "nale meeting undo?"
    references: ["Is there a meeting tomorrow?"]
"""


def test_repo_cases_are_valid():
    rep = load_dir(REPO / "cases", include_examples=True)
    assert rep.errors == []
    assert rep.cases, "expected at least the example cases"


def test_load_good_file(tmp_path):
    rep = load_file(write(tmp_path, "ml-en", "alice-movies.yaml", GOOD))
    assert rep.errors == []
    assert [c.id for c in rep.cases] == [
        "community/ml-en/alice-movies/001",
        "community/ml-en/alice-movies/002",
    ]
    assert is_validated(rep.cases[0]) and not is_validated(rep.cases[1])


def test_wrong_folder(tmp_path):
    rep = load_file(write(tmp_path, "ta-en", "alice.yaml", GOOD))
    assert any("file is in 'ta-en/'" in e for e in rep.errors)


def test_author_cannot_self_validate(tmp_path):
    text = GOOD.replace("validators: [bob, carol]", "validators: [alice, bob]")
    rep = load_file(write(tmp_path, "ml-en", "alice.yaml", text))
    assert any("cannot validate their own" in e for e in rep.errors)


def test_duplicate_ids(tmp_path):
    text = GOOD.replace('id: "002"', 'id: "001"')
    rep = load_file(write(tmp_path, "ml-en", "alice.yaml", text))
    assert any("duplicate id" in e for e in rep.errors)


def test_answer_must_be_a_choice(tmp_path):
    text = GOOD.replace("answer: positive", "answer: mixed")
    rep = load_file(write(tmp_path, "ml-en", "alice.yaml", text))
    assert any("answer must be one of the choices" in e for e in rep.errors)


def test_examples_skipped_by_default(tmp_path):
    write(tmp_path, "_examples", "x.yaml", GOOD)
    assert load_dir(tmp_path).cases == []
    assert len(load_dir(tmp_path, include_examples=True).cases) == 2


@pytest.mark.parametrize(
    "kwargs",
    [
        {"task": "classification", "choices": ["a"], "answer": "a"},
        {"task": "translation", "references": [""]},
        {"task": "rating", "gold_rating": 9, "scale": (0, 5)},
        {"task": "translation", "references": ["x"], "language": "xx-en"},
    ],
)
def test_schema_rejects(kwargs):
    base = {"id": "t/1", "language": "hi-en", "script": "latin", "instruction": "i",
            "input": "text"}
    with pytest.raises(ValidationError):
        Case(**(base | kwargs))
