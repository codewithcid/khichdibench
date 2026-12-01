import datetime as dt
import textwrap

import yaml

from khichdibench.cases import is_validated, load_dir, load_file
from khichdibench.review import (
    Candidate,
    GitHub,
    approvers,
    credits_md,
    guard,
    screen,
    set_file_keys,
    stamp,
)

NOW = dt.datetime(2026, 12, 1, tzinfo=dt.timezone.utc)

FILE = textwrap.dedent("""\
    # my movie cases
    author: Asha
    language: ml-en
    script: latin
    cases:
      - id: "001"
        task: classification
        instruction: "Positive or negative? Reply with one word."
        input: "padam kollam"   # nice film
        choices: [positive, negative]
        answer: positive
    """)


def review(login, state):
    return {"user": {"login": login}, "state": state}


def test_approvers_uses_latest_decision():
    reviews = [review("a", "APPROVED"), review("b", "CHANGES_REQUESTED"),
               review("b", "APPROVED"), review("c", "APPROVED"), review("c", "CHANGES_REQUESTED"),
               review("d", "APPROVED"), review("d", "COMMENTED"), review("e", "COMMENTED")]
    assert approvers(reviews) == ["a", "b", "d"]


def test_screen_rejects_author_bots_and_new_accounts():
    ok, rejected = screen([
        Candidate("Ravi"),
        Candidate("asha"),
        Candidate("helper[bot]", type="Bot"),
        Candidate("fresh", created_at="2026-11-20T00:00:00Z"),
        Candidate("ravi"),
    ], excluded={"asha"}, now=NOW)
    assert ok == ["ravi"]
    assert set(rejected) == {"asha", "helper[bot]", "fresh"}


def test_stamp_inserts_keys_and_keeps_comments():
    out, vals = stamp(FILE, ["ravi", "meera", "asha"], pr=42)
    assert vals == ["ravi", "meera"]  # the author is never added
    assert "# my movie cases" in out and "# nice film" in out
    doc = yaml.safe_load(out)
    assert doc["validators"] == ["ravi", "meera"] and doc["pr"] == 42
    assert out.index("validators:") < out.index("cases:")


def test_stamp_appends_and_keeps_pr():
    once, _ = stamp(FILE, ["ravi"], pr=42)
    twice, vals = stamp(once, ["meera", "ravi"], pr=99)
    assert vals == ["ravi", "meera"]
    assert yaml.safe_load(twice)["pr"] == 42
    assert twice.count("validators:") == 1


def test_stamp_quotes_handles_yaml_would_misread():
    out, vals = stamp(FILE, ["yes", "null", "1234", "ravi-k"], pr=1)
    assert yaml.safe_load(out)["validators"] == ["yes", "null", "1234", "ravi-k"] == vals


def test_set_file_keys_replaces_block_list():
    text = "author: a\nvalidators:\n  - x\n  - y\ncases: []\n"
    out = set_file_keys(text, {"validators": ["x", "y", "z"]})
    assert yaml.safe_load(out)["validators"] == ["x", "y", "z"]
    assert "  - x" not in out


def test_guard_rejects_hand_added_validators():
    head, _ = stamp(FILE, ["ravi"], pr=1)
    rep = guard([("cases/ml-en/asha-movies.yaml", None, head)], pr_author="asha")
    assert any("don't add validators" in e for e in rep.errors)
    assert any("'pr' is set automatically" in e for e in rep.errors)


def test_guard_checks_new_file_author():
    assert guard([("cases/ml-en/x.yaml", None, FILE)], pr_author="ASHA").errors == []
    assert guard([("cases/ml-en/x.yaml", None, FILE)], pr_author="someone").errors


def test_guard_allows_edits_to_recorded_files():
    base, _ = stamp(FILE, ["ravi", "meera"], pr=1)
    head = base.replace("padam kollam", "padam nalla kollam")
    assert guard([("cases/ml-en/x.yaml", base, head)], pr_author="maintainer").errors == []


def test_loader_applies_file_level_validators(tmp_path):
    d = tmp_path / "cases" / "ml-en"
    d.mkdir(parents=True)
    text, _ = stamp(FILE, ["Ravi", "meera"], pr=7)
    (d / "asha-movies.yaml").write_text(text, encoding="utf-8")
    rep = load_file(d / "asha-movies.yaml")
    assert rep.errors == []
    assert rep.cases[0].validators == ["meera", "ravi"]
    assert is_validated(rep.cases[0])


def test_loader_rejects_author_as_file_validator(tmp_path):
    d = tmp_path / "ml-en"
    d.mkdir()
    (d / "asha-x.yaml").write_text(FILE.replace("cases:", "validators: [asha]\ncases:"),
                                   encoding="utf-8")
    assert any("own case" in e for e in load_file(d / "asha-x.yaml").errors)


def test_credits(tmp_path):
    root = tmp_path / "cases"
    (root / "ml-en").mkdir(parents=True)
    done, _ = stamp(FILE, ["ravi", "meera"], pr=3)
    half, _ = stamp(FILE.replace("Asha", "ravi"), ["asha"], pr=4)
    (root / "ml-en" / "asha-movies.yaml").write_text(done, encoding="utf-8")
    (root / "ml-en" / "ravi-food.yaml").write_text(half, encoding="utf-8")
    assert len(load_dir(root).cases) == 2
    md = credits_md(root)
    assert "[@asha](https://github.com/asha) | 1 | 1 |" in md
    assert "[@ravi](https://github.com/ravi) | 1 | 1 |" in md
    waiting = md.split("## Waiting for validators")[1]
    assert "ravi-food.yaml" in waiting and "/pull/4" in waiting
    assert "asha-movies" not in waiting


class FakeGitHub:
    repo = "o/r"
    candidate = GitHub.candidate  # real lookup logic on top of the fake get()

    def __init__(self, merged=True, reviews=(), ages=None):
        self.merged, self.reviews, self.ages = merged, list(reviews), ages or {}

    def get(self, path):
        if path.startswith("/users/"):
            login = path.rsplit("/", 1)[1]
            return {"login": login, "type": "User",
                    "created_at": self.ages.get(login, "2020-01-01T00:00:00Z")}
        return {"merged": self.merged, "user": {"login": "asha"}}

    def pages(self, path):
        if path.endswith("/files"):
            return [{"filename": "cases/ml-en/asha-movies.yaml", "status": "added"},
                    {"filename": "README.md", "status": "modified"}]
        return self.reviews


def _repo(tmp_path):
    d = tmp_path / "cases" / "ml-en"
    d.mkdir(parents=True)
    (d / "asha-movies.yaml").write_text(FILE, encoding="utf-8")
    return d / "asha-movies.yaml"


def test_record_after_merge(tmp_path):
    from khichdibench.review import record

    f = _repo(tmp_path)
    gh = FakeGitHub(reviews=[review("ravi", "APPROVED"), review("asha", "APPROVED"),
                             review("newbie", "APPROVED")],
                    ages={"newbie": "2026-11-25T00:00:00Z"})
    msg = record(gh, 5, tmp_path, None, NOW)
    doc = yaml.safe_load(f.read_text(encoding="utf-8"))
    assert doc["validators"] == ["ravi"] and doc["pr"] == 5
    assert "1/2" in msg and "newbie" in msg and "/validate" in msg

    msg = record(gh.__class__(), 5, tmp_path, "meera", NOW)  # a later /validate comment
    assert yaml.safe_load(f.read_text(encoding="utf-8"))["validators"] == ["ravi", "meera"]
    assert "counts on the leaderboard" in msg


def test_record_on_open_pr_explains(tmp_path):
    from khichdibench.review import record

    f = _repo(tmp_path)
    msg = record(FakeGitHub(merged=False), 5, tmp_path, "meera", NOW)
    assert "Approve" in msg and f.read_text(encoding="utf-8") == FILE
