import json

from khichdibench.bot import open_discovered, pick, scores_comment
from khichdibench.hub import dtype_for, eligibility, parse_request
from khichdibench.report import export_json, readme_block, run_on, update_readme


def info(**kw):
    base = {
        "id": "Org/Tiny-1B-Instruct", "sha": "abc123", "gated": False,
        "pipeline_tag": "text-generation",
        "safetensors": {"total": 1_000_000_000},
        "config": {"tokenizer_config": {"chat_template": "{{ x }}"}},
        "siblings": [{"rfilename": "model.safetensors"}, {"rfilename": "config.json"}],
    }
    return base | kw


# ---------------------------------------------------------------- hub


def test_eligible_model():
    ok, why = eligibility(info())
    assert ok and "1.00B" in why


def test_ineligible_models():
    cases = {
        "not found": None,
        "gated": info(gated="manual"),
        "pipeline": info(pipeline_tag="text-to-image"),
        "safetensors": info(siblings=[{"rfilename": "pytorch_model.bin"}]),
        "trust_remote_code": info(config={"auto_map": {"AutoModel": "x.Y"},
                                          "tokenizer_config": {"chat_template": "t"}}),
        "chat template": info(config={"tokenizer_config": {}}),
        "parameter count": info(safetensors={"total": 676_864}),  # bogus Hub metadata
        "fits up to": info(safetensors={"total": 8_000_000_000}),
    }
    for expected, i in cases.items():
        ok, why = eligibility(i)
        assert not ok and expected in why, (expected, why)


def test_chat_template_file_counts():
    i = info(config={"tokenizer_config": {}},
             siblings=[{"rfilename": "model.safetensors"}, {"rfilename": "chat_template.jinja"}])
    assert eligibility(i)[0]


def test_dtype_for():
    assert dtype_for(info()) == "float32"
    assert dtype_for(info(safetensors={"total": 3_000_000_000})) == "bfloat16"


def test_parse_request():
    form = "### Model\n\nQwen/Qwen3-1.7B\n\n### Why\n\nbecause"
    assert parse_request(form) == "Qwen/Qwen3-1.7B"
    assert parse_request("### Model id\n\nhttps://huggingface.co/Qwen/Qwen3-1.7B/") == \
        "Qwen/Qwen3-1.7B"
    assert parse_request("### Model\n\n`google/gemma-3-1b-it`") == "google/gemma-3-1b-it"
    assert parse_request("### Model\n\nrm -rf /; echo") is None
    assert parse_request("### Model\n\n$(curl evil)/x") is None
    assert parse_request("no form here") is None


# ---------------------------------------------------------------- bot


class FakeGH:
    repo = "o/r"

    def __init__(self, issues):
        self.issues, self.log = issues, []

    def pages(self, path, params=None):
        return self.issues

    def comment(self, n, body):
        self.log.append(("comment", n, body))

    def label(self, n, *names):
        self.log.append(("label", n, names))

    def close(self, n):
        self.log.append(("close", n))

    def send(self, method, path, body):
        self.log.append(("send", method, body["title"]))


def issue(n, model, labels=()):
    return {"number": n, "body": f"### Model\n\n{model}",
            "labels": [{"name": x} for x in ("model-request", *labels)]}


def test_pick_skips_ineligible_and_returns_first_good(tmp_path):
    lookups = {"Org/Gated": info(id="Org/Gated", gated="auto"),
               "Org/Good": info(id="Org/Good"),
               "Org/Later": info(id="Org/Later")}
    gh = FakeGH([issue(1, "Org/Busy", ["evaluating"]), issue(2, "not a model"),
                 issue(3, "Org/Gated"), issue(4, "Org/Good"), issue(5, "Org/Later")])
    job = pick(gh, tmp_path, lookup=lookups.get)
    assert job["model"] == "Org/Good" and job["issue"] == 4 and job["dtype"] == "float32"
    assert job["revision"] == "abc123" and job["slug"] == "Org__Good"
    closed = [e[1] for e in gh.log if e[0] == "close"]
    assert closed == [2, 3]
    assert ("label", 4, ("evaluating",)) in gh.log
    assert not any(e[1] == 5 for e in gh.log)  # one model per run


def test_pick_closes_duplicates(tmp_path):
    (tmp_path / "Org__Good.json").write_text("{}", encoding="utf-8")
    gh = FakeGH([issue(7, "Org/Good")])
    assert pick(gh, tmp_path, lookup=lambda m: info(id=m)) is None
    assert ("close", 7) in gh.log and "already" in gh.log[0][2]


def test_open_discovered_dedupes(tmp_path):
    (tmp_path / "Org__Done.json").write_text("{}", encoding="utf-8")
    gh = FakeGH([{"title": "Evaluate Org/Old"}])
    opened = open_discovered(gh, tmp_path, [("Org/Old", ""), ("Org/Done", ""), ("Org/New", "")])
    assert opened == ["Org/New"]


# ---------------------------------------------------------------- report


def result(model, mt, sts, **kw):
    return {"model": model, "limit": 300, "date": "2026-12-01", **kw, "tasks": {
        "comi-lingua/mt-en": {"metric": "chrf++", "score": mt, "n": 300, "unparsed": 0,
                              "by_cmi": {"none": {"score": mt + 5, "n": 100}}},
        "comi-lingua/mt-romanized": {"metric": "chrf++", "score": 10.0, "n": 300,
                                     "unparsed": 0, "by_cmi": {}},
        "tanglish-sts": {"metric": "spearman", "score": sts, "n": 300, "unparsed": 0,
                         "distinct": 5, "by_cmi": {}},
    }}


RESULTS = [result("A/small", 30.0, 0.2, device="cuda"),
           result("B/big", 50.0, 0.5, device="cpu", dtype="float32", params=1_500_000_000)]


def test_run_on():
    assert run_on({"device": "cuda"}) == "GPU fp16"
    assert run_on({"device": "cpu", "dtype": "bfloat16"}) == "CPU bf16"
    assert run_on({"backend": "openai"}) == "API"


def test_export_json_ranks_and_normalises():
    data = export_json(RESULTS)
    assert [m["model"] for m in data["models"]] == ["B/big", "A/small"]
    assert data["models"][0]["tasks"]["tanglish-sts"]["score"] == 50.0
    assert data["models"][0]["tasks"]["comi-lingua/mt-en"]["by_cmi"] == {"none": 55.0}
    assert data["models"][0]["params"] == 1_500_000_000
    json.dumps(data)


def test_update_readme(tmp_path):
    p = tmp_path / "README.md"
    p.write_text("# T\n\n<!-- LEADERBOARD:START -->\nold\n<!-- LEADERBOARD:END -->\n\nrest\n",
                 encoding="utf-8")
    assert update_readme(p, RESULTS)
    text = p.read_text(encoding="utf-8")
    assert "old" not in text and "`B/big`" in text and text.endswith("rest\n")
    assert text.index("`B/big`") < text.index("`A/small`")
    assert not update_readme(p, RESULTS)  # idempotent
    assert "300 cases per task" in readme_block(RESULTS)


def test_scores_comment():
    data = export_json(RESULTS)
    msg = scores_comment(RESULTS[0], data)
    assert "#2 of 2" in msg and "tanglish-sts" in msg


def test_roman_share_and_column(tmp_path):
    from khichdibench.report import leaderboard
    from khichdibench.runner import score_task
    from khichdibench.schema import Case

    cases = [Case(id=f"t/r/{i}", task="translation", language="hi-en", script="mixed",
                  instruction="x", input="y", references=["ghar ja raha hoon"]) for i in range(4)]
    outs = {"t/r/0": "ghar ja raha hoon", "t/r/1": "घर जा रहा हूँ",
            "t/r/2": "ghar जा raha", "t/r/3": "main ghar ja raha"}
    res = score_task(cases, outs)
    assert res["roman_share"] == 50.0
    r = result("C/x", 40.0, 0.3)
    r["tasks"]["comi-lingua/mt-romanized"]["roman_share"] = 50.0
    md = leaderboard([r])
    assert "Roman script" in md and "| 50% |" in md
    assert export_json([r])["models"][0]["tasks"]["comi-lingua/mt-romanized"]["roman_share"] == 50.0
