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

A community case counts on the main leaderboard only after **two other native speakers**
confirm it by adding their handle to `validators:`. You can't validate your own case.
Reviewing other people's cases is a contribution in its own right, and an easy place to
start: look for open PRs labeled `needs-validation` in your language.
