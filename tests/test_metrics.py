import math

import pytest

from khichdibench.metrics import (
    chrf_pp,
    clean_translation,
    cmi,
    cmi_bucket,
    parse_choice,
    parse_rating,
    script_cmi,
    spearman,
)

CHOICES = ["happy", "upset", "neutral"]


@pytest.mark.parametrize(
    "output, expected",
    [
        ("upset", "upset"),
        ("Upset.", "upset"),
        ("**neutral**", "neutral"),
        ("Answer: happy", "happy"),
        ("The speaker seems upset about it.", "upset"),
        ("I think the answer is: neutral, not happy", "neutral"),
        ("", None),
        ("no idea", None),
    ],
)
def test_parse_choice(output, expected):
    assert parse_choice(output, CHOICES) == expected


def test_parse_choice_prefers_whole_words():
    assert parse_choice("unhappy customer", ["happy", "upset"]) is None


def test_parse_rating():
    assert parse_rating("4", (0, 5)) == 4
    assert parse_rating("Similarity: 3/5", (0, 5)) == 3
    assert parse_rating("I'd say 7, no wait, 2", (0, 5)) == 2
    assert parse_rating("very similar", (0, 5)) is None


def test_clean_translation():
    assert clean_translation('Translation: "Cancel the plan."\n\nNote: ...') == "Cancel the plan."
    assert clean_translation("  Hello there  ") == "Hello there"


def test_chrf_perfect_and_empty():
    assert chrf_pp("Cancel the plan.", ["Cancel the plan."]) == pytest.approx(100.0)
    assert chrf_pp("", ["Cancel the plan."]) == 0.0
    # best of several references
    assert chrf_pp("stay late at work", ["xyz", "stay late at work"]) == pytest.approx(100.0)


def test_spearman():
    assert spearman([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1.0)
    assert spearman([1, 2, 3, 4], [4, 3, 2, 1]) == pytest.approx(-1.0)
    assert spearman([1, 1, 1], [1, 2, 3]) == 0.0  # constant predictions
    assert not math.isnan(spearman([1, 2, 2, 3], [1, 2, 3, 3]))


def test_cmi_formula():
    assert cmi(["hi", "hi", "hi"]) == 0.0
    assert cmi(["hi", "en"]) == pytest.approx(50.0)
    assert cmi(["hi", "hi", "hi", "en", None]) == pytest.approx(25.0)
    assert cmi([None, None]) == 0.0


def test_script_cmi_ignores_parenthetical_glosses():
    glossed = "रश्मि देसाई (Rashami Desai) ने कहा"
    mixed = "मुझे office जाना है"
    assert script_cmi(glossed) == 0.0
    assert script_cmi(mixed) == pytest.approx(25.0)


def test_cmi_bucket():
    assert cmi_bucket(None) is None
    assert cmi_bucket(0.0) == "none"
    assert cmi_bucket(10.0) == "light"
    assert cmi_bucket(30.0) == "heavy"


def test_first_line_complete_never_changes_the_score():
    from khichdibench.backends import strip_reasoning
    from khichdibench.metrics import clean_translation, first_line_complete

    outputs = [
        "Hello there.\nThis is extra.",
        "Translation:\nHello there.\nMore",
        "Translation: Hello\nmore",
        "English translation\n: Hello\nmore",
        "English\ntranslation: Hi\nx",
        "English\nHello\nx",
        "Translation\nHello\n: x",
        "\n\n  \"Quoted line\"\nafter",
        "<think>plan\nstuff</think>\nAnswer line\nmore",
        "<think>never ends\nstill thinking",
        "Hi\n<think>x</think>\nbye",
        "no newline at all",
        "मैं घर जा रहा हूँ\nI am going home",
    ]
    for full in outputs:
        final = clean_translation(strip_reasoning(full))
        for cut in range(len(full) + 1):
            prefix = full[:cut]
            if first_line_complete(prefix):
                assert clean_translation(strip_reasoning(prefix)) == final, (full, cut)
    assert first_line_complete("Hello there.\n")
    assert not first_line_complete("Translation:\n")
    assert not first_line_complete("English\n")


def test_is_roman_script():
    from khichdibench.metrics import is_roman_script

    assert is_roman_script("kal office mein late tak rukna padega")
    assert not is_roman_script("कल office में late तक रुकना पड़ेगा")   # mixed counts as not Roman
    assert not is_roman_script("मैं घर जा रहा हूँ")
    assert not is_roman_script("")
    assert not is_roman_script("123 !!")


def test_cut_at_eos():
    from khichdibench.metrics import cut_at_eos

    assert cut_at_eos("मैं घर जा रहा हूँ। </s>") == "मैं घर जा रहा हूँ। "
    assert cut_at_eos("yes<|im_end|>\nmore") == "yes"
    assert cut_at_eos("a </s> b <|endoftext|> c") == "a "
    assert cut_at_eos("no marker") == "no marker"
    assert cut_at_eos("") == ""
