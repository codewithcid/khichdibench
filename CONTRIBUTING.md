# Contributing to KhichdiBench

Thanks for helping. There are three ways in, and two of them need no code at all.

| You are... | Do this | Time |
|---|---|---|
| A native speaker of any Indian language | [Write cases](cases/README.md) in your language | 15-30 min |
| A native speaker | [Validate someone else's cases](cases/README.md#validating-someone-elses-cases-5-minutes-no-code): read them, then approve the PR | 5-10 min |
| A Python developer | Add a dataset adapter, a backend, or fix a `good first issue` | 1-3 h |

## Setup

```bash
git clone https://github.com/codewithcid/khichdibench && cd khichdibench
uv sync --extra dev            # add --extra local to run models on your GPU
uv run pytest                  # should be green in a few seconds
uv run khichdi list
```

No GPU? Use any OpenAI-compatible endpoint, such as a local [Ollama](https://ollama.com):

```bash
uv run khichdi run --backend openai --base-url http://localhost:11434/v1 \
    --model qwen2.5:1.5b --limit 50
```

## Pull requests

1. One topic per PR: a batch of cases, one adapter, or one fix.
2. `uv run ruff check . && uv run pytest && uv run khichdi validate` must pass.
   CI runs the same commands.
3. Fill in the PR template.
4. A maintainer replies within **48 hours**. If you hear nothing, ping us on the PR.

## Adding a dataset

Adapters live in [`src/khichdibench/sources.py`](src/khichdibench/sources.py). A dataset
qualifies if it:

- has an open license that allows redistribution of derived evaluations (CC-BY, CC-BY-SA,
  MIT, Apache, ...),
- is human-written or human-verified code-mixed text (not machine-translated),
- has a test split with labels or references we can score automatically.

Write the adapter, register it in `SOURCES`, add a test, and note the license and citation
in the README's dataset table.

## Using AI tools

AI-assisted **code** is welcome if you understand and can explain every line, the tests pass,
and you say in the PR that you used AI. Please keep PRs small.

**Cases must be written by people.** The benchmark measures how models handle real human
code-mixing, so machine-generated cases defeat its purpose. PRs with generated cases will be
closed.

## Recognition

Everyone who writes or validates a case is listed in [CONTRIBUTORS.md](CONTRIBUTORS.md), with
counts per person. It updates automatically when a case PR is merged. Code contributors
appear in GitHub's contributor graph, and everyone is credited by name in release notes.

## Code of Conduct

This project follows the [Contributor Covenant](CODE_OF_CONDUCT.md). Be kind. Many
contributors are making their first open-source PR here.
