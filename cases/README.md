# Writing cases for KhichdiBench

This is the easiest way to contribute, and you don't need to know any ML. If you speak a
code-mixed Indian language (Hinglish, Tanglish, Malayalam-English, Kanglish, Benglish, ...),
you know things no model has been trained on well. Write them down here.

## 1. Pick your language folder

| Folder | Language pair |
|---|---|
| `hi-en/` | Hindi-English (Hinglish) |
| `bn-en/` | Bengali-English |
| `mr-en/` | Marathi-English |
| `gu-en/` | Gujarati-English |
| `pa-en/` | Punjabi-English |
| `ta-en/` | Tamil-English (Tanglish) |
| `te-en/` | Telugu-English |
| `kn-en/` | Kannada-English |
| `ml-en/` | Malayalam-English |
| `or-en/` | Odia-English |
| `as-en/` | Assamese-English |
| `ur-en/` | Urdu-English |

Missing yours? Open an issue with the "New language" template.

## 2. Create one file

`cases/<language>/<your-github-handle>-<topic>.yaml`, for example `cases/ml-en/sidhardh-movies.yaml`.
Start from [`_examples/example-hinglish.yaml`](_examples/example-hinglish.yaml).

```yaml
author: your-github-handle
language: ml-en
script: latin          # latin = romanized, native = Malayalam script, mixed = both
cases:
  - id: "001"
    task: classification
    instruction: "Is this review positive, negative or mixed? Reply with one word."
    input: "padam kollam pakshe second half kurachu lag aanu"
    choices: [positive, negative, mixed]
    answer: mixed
    tags: [sentiment, movies]

  - id: "002"
    task: translation
    instruction: "Translate this message into English. Reply with only the translation."
    input: "nale office il varan pattilla, fever aanu"
    references:
      - "I can't come to the office tomorrow, I have a fever."
    tags: [chat, everyday]
```

### Task types

| `task` | Required fields | Scored by |
|---|---|---|
| `classification` | `choices` (2+), `answer` (one of the choices) | accuracy |
| `translation` | `references` (1+; more references make scoring fairer) | chrF++ |
| `rating` | `gold_rating`, `scale: [low, high]` | Spearman correlation |

## 3. What makes a good case

- **Real.** Write the way people actually text, comment or talk. Spelling varies in
  romanized text, and that variation is part of the test.
- **Unambiguous.** Another native speaker should agree with your answer without hesitating.
  If it depends on context the model can't see, leave it out.
- **Yours.** Write it yourself. Don't copy from copyrighted sources, and don't paste
  machine-generated text. Cases are released under CC-BY-4.0.
- **Small batches.** 5-20 cases per pull request is ideal. Reviewers are volunteers.
- **No personal data.** No real names of private people, phone numbers or addresses.

## 4. Validate locally (optional; CI runs this too)

```bash
uv run khichdi validate
```

## 5. Validation by other speakers

A community case counts on the leaderboard only after **two other native speakers** confirm
it. You don't edit anything for this: validators are recorded from GitHub automatically.
Don't add a `validators:` or `pr:` line yourself; CI will ask you to remove it.

1. You open a PR with your file. It's labeled with your language and `needs-validation`.
2. Native speakers review it on GitHub. Ask friends who speak the language. That's the
   fastest way to get your cases counted.
3. When the PR is merged, a bot writes everyone who **approved** it into your file and credits
   them in [CONTRIBUTORS.md](../CONTRIBUTORS.md).

## Validating someone else's cases (5 minutes, no code)

You need a GitHub account at least 30 days old, and you can't validate your own cases.

**On an open PR** (find one in your language under the
[`needs-validation`](https://github.com/codewithcid/khichdibench/pulls?q=is%3Apr+label%3Aneeds-validation) label):

1. Open the **Files changed** tab and read every case.
2. For each one, ask: *Is this how people really write? Would I give the same answer? Is the
   reference translation right?*
3. If something's wrong, click the line and leave a comment.
4. When every case looks right, click **Review changes → Approve**.

**On a merged PR** (listed under
[Waiting for validators](../CONTRIBUTORS.md#waiting-for-validators)): read the file, and if
every case looks right, comment `/validate` on the PR it links to. The bot records you and
replies. If a merged case is wrong, open an issue instead.

Approve only cases you've actually checked. One careless approval lets a wrong answer into
the benchmark, and every model gets scored against it.
