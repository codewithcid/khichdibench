# Good first issues (drafts)

Ready to paste into GitHub. Each one names the files to touch and what "done" means.
Suggested labels are in brackets.

---

### Cases — no code needed

**1. Write 10 Malayalam-English cases** [cases, good first issue, ml-en]
Create `cases/ml-en/<handle>-<topic>.yaml` following `cases/README.md`. Any mix of
classification and translation. Done when `khichdi validate` passes and the PR is open.

**2. Write 10 Tanglish cases** [cases, good first issue, ta-en]
Same as #1 for `cases/ta-en/`. Ideas: cricket banter, movie reviews, college WhatsApp.

**3. Write 10 Kannada-English cases** [cases, good first issue, kn-en]

**4. Write 10 Telugu-English cases** [cases, good first issue, te-en]

**5. Write 10 Bengali-English cases** [cases, good first issue, bn-en]

**6. Write 10 Marathi-English cases** [cases, good first issue, mr-en]

**7. Hinglish sarcasm set** [cases, hi-en, help wanted]
Sarcasm is where code-mixed text is hardest. Write 15 `classification` cases
(`choices: [sarcastic, sincere]`) taken from everyday chat style. Each needs an answer two
other speakers would agree with.

---

### Data quality — native speakers

**8. Audit 50 COMI-LINGUA translation references** [data-quality, hi-en, help wanted]
In 630 of 4,794 checkable Hinglish→English rows (13%), the references share no
Latin-script word with the source.
Most are fine (annotators correctly dropped web boilerplate like "News For ALL"), but some
are misaligned. Run `uv run python scripts/flag_comi_references.py --n 50` to list 50
flagged rows, then mark each `ok` / `misaligned` in a CSV under `docs/audits/`. We'll exclude misaligned
rows and report them upstream to the dataset authors.

---

### Code — Python

**9. Dataset adapter: TanglishMedBench** [dataset, good first issue, python]
`anthea1407/tanglishmedbench` (CC-BY-4.0) has 700 human-written Tanglish medical queries.
Decide which column can be scored automatically, write `tanglish_medbench()` in
`src/khichdibench/sources.py`, register it, and add a test with a 3-row fixture.

**10. Add Indi-RomCoM when its data is released** [dataset, help wanted]
Paper: arXiv 2606.30790 (romanized instructions in 4 Indic languages, 3 mixing levels).
First check whether the data is public and what its license is, then write an adapter that
maps its mixing levels onto `cmi`.

**11. Romanized CMI with a word-level language-ID model** [enhancement, python, ml]
`script_cmi` only works when English is in Latin script and the Indic language is in native
script. For fully romanized text (Tanglish), tag each token's language with a word-level
language-ID (LID) model, then reuse `metrics.cmi`. Few ready-made models exist: survey what's
on the HF Hub first (one example is a Malayalam-English tagger,
`Anjana2002/Language-Identification-for-Malayalam-English-Code-Mixed-Text`), or train a small
tagger on token-level LID data such as COMI-LINGUA's LID task. Done when TanglishSTS cases
get a `cmi` value and the leaderboard shows a mixing breakdown for them.

**12. `khichdi run --dry-run`** [enhancement, good first issue, python]
Print the tasks, case counts and one rendered prompt per task without calling a model.
Touch `cli.py` and add a test.

**13. Confidence intervals** [enhancement, python, help wanted]
Add bootstrap 95% CIs to `score_task` (1,000 resamples, fixed seed) and show them in
the leaderboard as `54.2 ± 1.8`. Without CIs, small differences between models get
overread.

**14. Windows + macOS in CI** [ci, good first issue]
Add `windows-latest` and `macos-latest` to the matrix in `.github/workflows/ci.yml`.
Fix any path or encoding issues the tests reveal (the maintainer develops on Windows).

**15. Few-shot mode** [enhancement, python]
Add `--shots N`, which prepends N fixed examples from the same task (excluded from
scoring) to each prompt. Small models often fail on format, not language, and few-shot
separates the two.
