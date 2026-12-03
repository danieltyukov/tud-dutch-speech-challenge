"""Checks for scripts/repair_text.py: the training text built from the book text and what was heard.

Needs the training environment (espeak-ng through Piper, for the phoneme comparisons):
    python tests/test_repair_text.py
"""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "scripts"))

from repair_text import align, edges_agree, merge  # noqa: E402


def test_alignment_lets_either_side_stick_out():
    book = "neef pieter stastok maar naar een zekeren student".split()
    heard = "eindelijk begonnen was met niet meer naar mijn neef pieter staarstok maar naar een zekere student".split()
    pairs = align(book, heard)
    assert pairs[0] == (0, 8) and pairs[-1] == (7, 15), pairs
    assert align("a b c".split(), "x y z".split()) == []


def test_a_text_that_fits_is_kept_with_its_punctuation():
    book = "Daar stelde hij zich altijd weer voor, dat hij zijn tijd zou kunnen doorbrengen."
    assert merge(book, "daar stelde hij zich altijd weer voor dat hij zijn tijd zou kunnen doorbrengen") == (book, "book")
    # old spelling against the recogniser's modern spelling is still the same text
    old = "De menschen wenschten den man eene goede reis."
    assert merge(old, "De mensen wensten de man een goede reis.") == (old, "book")


def test_words_heard_before_the_text_are_put_in_front():
    book = "neef Pieter Stastok, maar naar een zekeren student Stastok navraag te doen"
    heard = ("Eindelijk begonnen was met niet meer naar mijn neef Pieter staarstok, "
             "maar naar een zekere student staarstok navraag te doen.")
    text, source = merge(book, heard)
    assert source == "book+heard"
    assert text == "Eindelijk begonnen was met niet meer naar mijn " + book, text


def test_words_heard_after_the_text_are_put_behind():
    book = "Hij drinkt alleen op marktdagen en kermissen,"
    heard = "Hij drinkt alleen op marktdagen en kermissen en dan nog matig."
    text, source = merge(book, heard)
    assert (text, source) == ("Hij drinkt alleen op marktdagen en kermissen en dan nog matig.", "book+heard"), text


def test_text_that_was_not_read_is_cut():
    book = "in het aangezicht geprezen; nooit een vriend, zelfs geen kunstvriend."
    text, source = merge(book, "Nooit een vriend, zelfs geen kunstvriend.")
    assert (text, source) == ("nooit een vriend, zelfs geen kunstvriend.", "book-trimmed"), text


def test_a_name_at_the_boundary_stays_as_the_book_spells_it():
    # the recogniser splits the name in two; the words after it were heard beyond the text
    text, source = merge("ik zag neef Stastok", "Ik zag neef staar stok op de markt.")
    assert (text, source) == ("ik zag neef Stastok op de markt.", "book+heard"), text
    text, source = merge("Stastok ging naar huis", "Mijn neef staar stok ging naar huis.")
    assert (text, source) == ("Mijn neef Stastok ging naar huis", "book+heard"), text


def test_a_text_about_something_else_does_not_align():
    assert merge("De baker kwam des morgens vroeg in huis.", "Het regende de hele dag in Amsterdam en omstreken.") == (None, None)


def test_edges_are_compared_as_sounds():
    assert edges_agree("zoo ging hij naar huis", "zo ging hij naar huis")
    assert not edges_agree("eindelijk ging hij naar huis", "ging hij naar huis")
    assert not edges_agree("ging hij naar huis toe", "ging hij naar")


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
    print(f"{len(tests)} tests passed")
