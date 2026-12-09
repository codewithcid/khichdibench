"""Scoring helpers: answer parsing, task metrics, and the Code-Mixing Index."""

from __future__ import annotations

import math
import re
import unicodedata

from sacrebleu.metrics import CHRF

_CHRF = CHRF(word_order=2)  # chrF++

# --------------------------------------------------------------------------- parsing

_ANSWER_PREFIX = re.compile(r"(?:final\s+)?answer\s*(?:is)?\s*[:\-]?\s*", re.IGNORECASE)


def _norm(s: str) -> str:
    s = unicodedata.normalize("NFKC", s).strip().lower()
    return s.strip(" \t\n\"'`*.。,!?:;()[]{}")


def parse_choice(output: str, choices: list[str]) -> str | None:
    """Map a free-text model output onto one of ``choices`` (or None).

    Order of preference: exact match, text right after "answer:", then the
    earliest whole-word occurrence of any choice (longest wins on ties).
    """
    if not output:
        return None
    by_norm = {_norm(c): c for c in choices}
    whole = _norm(output)
    if whole in by_norm:
        return by_norm[whole]
    first_line = _norm(output.strip().splitlines()[0]) if output.strip() else ""
    if first_line in by_norm:
        return by_norm[first_line]

    m = _ANSWER_PREFIX.search(output)
    if m:
        tail = output[m.end():]
        hit = _earliest(tail, choices)
        if hit:
            return hit
    return _earliest(output, choices)


def _earliest(text: str, choices: list[str]) -> str | None:
    best: tuple[int, int, str] | None = None
    for c in choices:
        pat = re.compile(r"(?<!\w)" + re.escape(c) + r"(?!\w)", re.IGNORECASE)
        m = pat.search(text)
        if m:
            key = (m.start(), -len(c), c)
            if best is None or key < best:
                best = key
    return best[2] if best else None


_INT = re.compile(r"-?\d+(?:\.\d+)?")


def parse_rating(output: str, scale: tuple[int, int]) -> float | None:
    """First number in the output that falls inside ``scale``."""
    lo, hi = scale
    for tok in _INT.findall(output or ""):
        v = float(tok)
        if lo <= v <= hi:
            return v
    return None


# End-of-text markers some tokenizers emit as plain text instead of as special tokens
# (sarvam-1 ends answers with a literal "</s>"). Nothing after one is part of the answer.
_EOS_MARKERS = ("</s>", "<|endoftext|>", "<|im_end|>", "<|eot_id|>", "<|end|>", "<eos>",
                "<end_of_turn>")


def cut_at_eos(output: str) -> str:
    """Drop everything from the first literal end-of-text marker on."""
    text = output or ""
    cut = min((i for i in (text.find(m) for m in _EOS_MARKERS) if i >= 0), default=len(text))
    return text[:cut]


_TRANSLATION_PREFIX = re.compile(r"^(?:english\s+)?translation\s*:\s*", re.IGNORECASE)
_THINK_BLOCK = re.compile(r"<think>.*?</think>", re.DOTALL)


def first_line_complete(generated: str) -> bool:
    """True once more output can't change ``clean_translation(strip_reasoning(output))``.

    Scoring keeps only the first non-empty line after an optional "Translation:" label, so
    generation can stop as soon as that line has ended. Used as a stopping rule to make CPU
    runs fast without changing any score.
    """
    text = _THINK_BLOCK.sub("", generated)
    if "<think>" in text:
        text = text.split("<think>")[0]
    text = text.lstrip()
    # Could the text so far still grow into the label? (Its \s can span newlines.)
    norm = re.sub(r"\s+", " ", text.lower()).strip()
    if "english translation:".startswith(norm) or "translation:".startswith(norm):
        return False
    return re.search(r"\S[^\n]*\n", _TRANSLATION_PREFIX.sub("", text)) is not None


def clean_translation(output: str) -> str:
    """Strip common chat-model wrappers ("Translation:", quotes) from a translation."""
    text = (output or "").strip()
    text = _TRANSLATION_PREFIX.sub("", text)
    lines = [ln for ln in text.splitlines() if ln.strip()]
    text = lines[0].strip() if lines else ""
    if len(text) >= 2 and text[0] == text[-1] and text[0] in "\"'“”":
        text = text[1:-1]
    return text.strip("“”").strip()


# --------------------------------------------------------------------------- metrics


def chrf_pp(hypothesis: str, references: list[str]) -> float:
    """Sentence-level chrF++ (0-100) against one or more references."""
    refs = [r for r in references if r and r.strip()]
    return float(_CHRF.sentence_score(hypothesis or "", refs).score)


def _ranks(xs: list[float]) -> list[float]:
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    ranks = [0.0] * len(xs)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        avg = (i + j) / 2 + 1
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1
    return ranks


def spearman(a: list[float], b: list[float]) -> float:
    """Spearman's rho with average ranks for ties. Returns 0.0 if undefined."""
    if len(a) != len(b) or len(a) < 2:
        return 0.0
    ra, rb = _ranks(a), _ranks(b)
    ma, mb = sum(ra) / len(ra), sum(rb) / len(rb)
    cov = sum((x - ma) * (y - mb) for x, y in zip(ra, rb, strict=True))
    va = math.sqrt(sum((x - ma) ** 2 for x in ra))
    vb = math.sqrt(sum((y - mb) ** 2 for y in rb))
    if va == 0 or vb == 0:
        return 0.0
    return cov / (va * vb)


# --------------------------------------------------------------------------- CMI

_TOKEN = re.compile(r"\S+")


def _script_of(token: str) -> str | None:
    """'latin', 'indic' or None (numbers, punctuation, emoji, ...)."""
    latin = indic = 0
    for ch in token:
        if not ch.isalpha():
            continue
        name = unicodedata.name(ch, "")
        if name.startswith("LATIN"):
            latin += 1
        elif any(
            name.startswith(s)
            for s in (
                "DEVANAGARI", "BENGALI", "GURMUKHI", "GUJARATI", "ORIYA",
                "TAMIL", "TELUGU", "KANNADA", "MALAYALAM", "ARABIC",
            )
        ):
            indic += 1
    if latin == indic == 0:
        return None
    return "latin" if latin >= indic else "indic"


def is_roman_script(text: str) -> bool:
    """True if the text has Latin-script words and no Indic-script words at all."""
    tags = {_script_of(t) for t in _TOKEN.findall(text or "")}
    return "latin" in tags and "indic" not in tags


def cmi(tags: list[str | None]) -> float:
    """Code-Mixing Index (Das & Gambäck, 2014) from per-token language tags.

    ``None`` tags are language-independent tokens. Returns 0-100.
    """
    n = len(tags)
    tagged = [t for t in tags if t is not None]
    u = n - len(tagged)
    if n == u or not tagged:
        return 0.0
    counts: dict[str, int] = {}
    for t in tagged:
        counts[t] = counts.get(t, 0) + 1
    return 100.0 * (1.0 - max(counts.values()) / (n - u))


_PAREN = re.compile(r"\([^)]*\)")


def script_cmi(text: str) -> float:
    """CMI using script as a proxy for language.

    Parenthesised spans are removed first: news-style glosses such as
    "रश्मि देसाई (Rashami Desai)" repeat a word in the other script and are not
    code-mixing. Valid only for native-script text where English appears in
    Latin script (e.g. Devanagari Hinglish); romanized sources leave ``cmi`` empty.
    """
    return cmi([_script_of(t) for t in _TOKEN.findall(_PAREN.sub(" ", text))])


CMI_BUCKETS: list[tuple[str, float, float]] = [
    ("none", 0.0, 0.01),
    ("light", 0.01, 17.0),
    ("heavy", 17.0, 100.01),
]


def cmi_bucket(value: float | None) -> str | None:
    if value is None:
        return None
    for name, lo, hi in CMI_BUCKETS:
        if lo <= value < hi:
            return name
    return None
