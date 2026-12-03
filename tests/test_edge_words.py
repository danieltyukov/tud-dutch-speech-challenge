"""Checks for the clip-boundary filter of build_trainset.py: python tests/test_edge_words.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

# build_trainset imports pandas and the repo's helpers at module level; the filter itself
# needs neither, so load only the functions under test when those are missing.
try:
    from build_trainset import edge_words_match
except ModuleNotFoundError:
    import re

    src = (Path(__file__).resolve().parents[1] / "scripts" / "build_trainset.py").read_text(encoding="utf-8")
    start = src.index("_PUNCT = ")
    end = src.index("def main():")
    import difflib, string  # noqa: E401,F401  (used by the extracted code)

    scope = {"difflib": difflib, "re": re, "string": string}
    exec(src[start:end], scope)
    edge_words_match = scope["edge_words_match"]


def test_same_words_match():
    assert edge_words_match("Zeker, antwoordde ik.", "zeker antwoordde ik")


def test_old_spelling_is_the_same_word():
    assert edge_words_match("Den volgenden morgen kwamen de menschen", "de volgende morgen kwamen de mensen")


def test_audio_that_starts_after_the_first_word():
    assert not edge_words_match("De ander mag japonnen passen", "ander mag japonnen passen")


def test_text_that_starts_inside_a_word():
    assert not edge_words_match("k voel me als een heldin", "ik voel me als een heldin")
    assert not edge_words_match("e familie is sedert eeuwen conservatief", "de familie is seder eeuwen conservatief")


def test_one_word_heard_as_two_or_two_as_one():
    assert edge_words_match("van daar het kille egoïsme", "vandaar het kiele egoïsme")
    assert edge_words_match("Plotseling riep hij, overeindspringend", "plotseling riep hij overeind springend")


def test_missing_last_word():
    assert not edge_words_match("hij is weggegaan en laat zijn vrouw achter", "hij is weggegaan en laat zijn vrouw")


def test_empty_transcript():
    assert not edge_words_match("Ja.", "")


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_")]
    for name, fn in tests:
        fn()
        print("ok", name)
    print(len(tests), "tests passed")
