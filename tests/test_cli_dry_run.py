from khichdibench.cli import main
from khichdibench.schema import Case


def test_dry_run_prints_tasks_counts_and_prompt_without_model(monkeypatch, capsys, tmp_path):
    cases = [
        Case(
            id="ta-en/001",
            task="classification",
            language="ta-en",
            script="latin",
            instruction="Is this review positive, negative or mixed? Reply with one word.",
            input="padam kollam pakshe second half kurachu lag aanu",
            choices=["positive", "negative", "mixed"],
            answer="mixed",
        ),
        Case(
            id="ta-en/002",
            task="classification",
            language="ta-en",
            script="latin",
            instruction="Is this review positive, negative or mixed? Reply with one word.",
            input="nalla padam",
            choices=["positive", "negative", "mixed"],
            answer="positive",
        ),
    ]

    def fake_collect_tasks(task_ids, cases_dir, include_unvalidated=False):
        return {"community/ta-en/classification": cases}

    def fail_make_backend(*args, **kwargs):
        raise AssertionError("dry-run must not create or call a model backend")

    monkeypatch.setattr("khichdibench.runner.collect_tasks", fake_collect_tasks)
    monkeypatch.setattr("khichdibench.backends.make_backend", fail_make_backend)

    out_dir = tmp_path / "results"
    rc = main([
        "run",
        "--backend", "oracle",
        "--model", "test-model",
        "--tasks", "community/ta-en/classification",
        "--limit", "1",
        "--out", str(out_dir),
        "--dry-run",
    ])

    assert rc == 0
    output = capsys.readouterr().out
    assert "Dry run: 1 task(s); no model called" in output
    assert "Task: community/ta-en/classification" in output
    assert "Case count: 1" in output
    assert "Rendered prompt:" in output
    assert "user: Is this review positive, negative or mixed? Reply with one word." in output
    assert "padam kollam pakshe second half kurachu lag aanu" in output
    assert "nalla padam" not in output
    assert not out_dir.exists()
