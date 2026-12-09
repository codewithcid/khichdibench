import json

from khichdibench.backends import Backend, OracleBackend, strip_reasoning
from khichdibench.report import leaderboard
from khichdibench.runner import evaluate, score_task, stable_sample
from khichdibench.schema import Case


def mk(i: int, task: str, **kw) -> Case:
    base = {"id": f"t/{task}/{i}", "task": task, "language": "hi-en", "script": "mixed",
            "instruction": "do it", "input": f"input {i}"}
    if task == "classification":
        base |= {"choices": ["yes", "no"], "answer": "yes" if i % 2 else "no"}
    elif task == "translation":
        base |= {"references": [f"reference sentence number {i}"], "cmi": 5.0 * i}
    else:
        base |= {"gold_rating": float(i % 6), "scale": (0, 5)}
    return Case(**(base | kw))


TASKS = {
    "x/cls": [mk(i, "classification") for i in range(10)],
    "x/mt": [mk(i, "translation") for i in range(10)],
    "x/sts": [mk(i, "rating") for i in range(10)],
}


class Constant(Backend):
    name = "constant"

    def generate(self, requests):
        return ["yes" for _ in requests]


def test_oracle_scores_perfectly(tmp_path):
    res = evaluate(OracleBackend("oracle"), TASKS, tmp_path, limit=None, log=lambda *_: None)
    assert res["tasks"]["x/cls"]["score"] == 100.0
    assert res["tasks"]["x/mt"]["score"] == 100.0
    assert res["tasks"]["x/sts"]["score"] == 1.0


def test_constant_backend(tmp_path):
    res = evaluate(Constant("const"), TASKS, tmp_path, limit=None, log=lambda *_: None)
    assert res["tasks"]["x/cls"]["score"] == 50.0
    assert res["tasks"]["x/sts"]["unparsed"] == 10
    assert res["tasks"]["x/sts"]["score"] == 0.0


def test_cache_is_reused(tmp_path):
    calls = []

    class Counting(OracleBackend):
        def generate(self, requests):
            calls.append(len(requests))
            return super().generate(requests)

    evaluate(Counting("c"), TASKS, tmp_path, limit=None, log=lambda *_: None)
    evaluate(Counting("c"), TASKS, tmp_path, limit=None, log=lambda *_: None)
    assert sum(calls) == 30  # second run hit the cache


def test_stable_sample_is_order_independent():
    cases = TASKS["x/cls"]
    a = [c.id for c in stable_sample(cases, 4)]
    b = [c.id for c in stable_sample(list(reversed(cases)), 4)]
    assert a == b and len(a) == 4


def test_cmi_breakdown():
    out = {c.id: (c.references or [""])[0] for c in TASKS["x/mt"]}
    res = score_task(TASKS["x/mt"], out)
    assert set(res["by_cmi"]) == {"none", "light", "heavy"}


def test_strip_reasoning():
    assert strip_reasoning("<think>hmm</think>\nyes") == "yes"
    assert strip_reasoning("<think>never ends") == ""


def test_rescore_from_cache(tmp_path):
    from khichdibench.backends import CachedBackend

    first = evaluate(OracleBackend("m"), TASKS, tmp_path, limit=None, log=lambda *_: None)
    again = evaluate(CachedBackend("m"), TASKS, tmp_path, limit=None, log=lambda *_: None)
    assert {t: v["score"] for t, v in first["tasks"].items()} == \
        {t: v["score"] for t, v in again["tasks"].items()}


def test_cached_backend_refuses_missing(tmp_path):
    import pytest

    from khichdibench.backends import CachedBackend

    with pytest.raises(RuntimeError, match="no cached output"):
        evaluate(CachedBackend("new"), TASKS, tmp_path, limit=None, log=lambda *_: None)


def test_constant_rating_is_flagged(tmp_path):
    res = evaluate(Constant("const"), TASKS, tmp_path, limit=None, log=lambda *_: None)
    assert res["tasks"]["x/sts"]["distinct"] == 1
    assert "†" in leaderboard([res])


def test_leaderboard_renders(tmp_path):
    evaluate(Constant("const"), TASKS, tmp_path, limit=None, log=lambda *_: None)
    data = json.loads((tmp_path / "const.json").read_text(encoding="utf-8"))
    md = leaderboard([data])
    assert "`const`" in md and "x/cls" in md


def test_rescore_keeps_the_run_date(tmp_path):
    import json

    from khichdibench.cli import main

    evaluate(OracleBackend("m"), TASKS, tmp_path, limit=None, log=lambda *_: None)
    p = tmp_path / "m.json"
    data = json.loads(p.read_text(encoding="utf-8"))
    data["date"] = "2020-01-01"
    p.write_text(json.dumps(data), encoding="utf-8")
    import khichdibench.runner as runner

    orig = runner.collect_tasks
    runner.collect_tasks = lambda *a, **k: TASKS
    try:
        assert main(["rescore", "--model", "m", "--out", str(tmp_path)]) == 0
    finally:
        runner.collect_tasks = orig
    assert json.loads(p.read_text(encoding="utf-8"))["date"] == "2020-01-01"
