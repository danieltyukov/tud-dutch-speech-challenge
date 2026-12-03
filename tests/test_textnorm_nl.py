"""Checks for scripts/textnorm_nl.py. Run with pytest, or directly: python tests/test_textnorm_nl.py"""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "scripts"))

from textnorm_nl import apply_asr_evidence, modernise, modernise_word  # noqa: E402


def test_sch_endings_lose_the_ch():
    cases = {
        "mensch": "mens", "menschen": "mensen", "Fransche": "Franse", "wenscht": "wenst",
        "wenschten": "wensten", "tusschen": "tussen", "flesch": "fles", "bosschen": "bossen",
        "visch": "vis", "frissche": "frisse", "eisch": "eis", "gedruisch": "gedruis",
        "menschelijk": "menselijk", "valschheid": "valsheid",
    }
    for old, new in cases.items():
        assert modernise_word(old) == new, (old, modernise_word(old), new)


def test_living_isch_adjectives_stay():
    for word in ["logisch", "Belgische", "fantastische", "Russisch", "typisch", "elektrischen"]:
        assert modernise_word(word) == word, (word, modernise_word(word))


def test_words_without_the_pattern_stay():
    for word in ["schip", "geschiedenis", "school", "zoo", "groote", "oogen", "de", "was"]:
        assert modernise_word(word) == word, (word, modernise_word(word))


def test_circumflex_y_and_apostrophe():
    cases = {"zoû": "zou", "weêr": "weer", "elkaâr": "elkaar", "hy": "hij", "Zy": "Zij",
             "myn": "mijn", "een'": "een", "zijn'": "zijn"}
    for old, new in cases.items():
        assert modernise_word(old) == new, (old, modernise_word(old), new)


def test_sch_before_a_consonant_inside_a_word():
    cases = {"Engelschman": "Engelsman", "vischmarkt": "vismarkt", "menschdom": "mensdom",
             "menschlievend": "menslievend", "wenschte": "wenste"}
    for old, new in cases.items():
        assert modernise_word(old) == new, (old, modernise_word(old), new)
    # sch before r, sch before a vowel and sch at the start of a word are left alone
    for word in ["beschrijven", "geschreven", "misschien", "Schmidt", "schrijven", "geschiedenis"]:
        assert modernise_word(word) == word, (word, modernise_word(word))


def test_words_the_reader_says_differently():
    cases = {"mijnheer": "mijnheer", "Mijnheer": "Mijnheer", "pleizier": "plezier", "pleizierig": "plezierig",
             "nauwlijks": "nauwelijks", "moeielijk": "moeilijk", "moeielijkheid": "moeilijkheid",
             "teekenen": "tekenen", "onderteekenen": "ondertekenen", "vreeselijke": "vreselijke"}
    for old, new in cases.items():
        assert modernise_word(old) == new, (old, modernise_word(old), new)
    # same sounds in either spelling: left alone
    for word in ["teeken", "teekening", "zoodra", "hooren", "neen", "elkander", "nauwelijks"]:
        assert modernise_word(word) == word, (word, modernise_word(word))


def test_case_of_the_word_is_kept():
    assert modernise_word("MENSCH") == "MENS"
    assert modernise_word("Menschen") == "Mensen"


def test_sentence_keeps_punctuation_and_untouched_words():
    assert modernise("De menschen wenschten eene Fransche flesch.") == "De mensen wensten eene Franse fles."
    assert modernise("Hy zeide: 'tusschen ons, het is logisch!'") == "Hij zeide: 'tussen ons, het is logisch!'"


def test_case_endings_change_only_with_asr_evidence():
    text = "Den man gaf hij eene hand."
    assert apply_asr_evidence(text, "de man gaf hij een hand") == ("De man gaf hij een hand.", 2)
    assert apply_asr_evidence(text, "den man gaf hij eene hand") == (text, 0)


def test_asr_evidence_ignores_pairs_outside_the_list():
    text = "Hij zag het huis."
    assert apply_asr_evidence(text, "hij zag de huis") == (text, 0)
    assert apply_asr_evidence(text, "") == (text, 0)


def test_a_clip_without_a_corpus_transcript_keeps_its_text():
    # speaker 496 has clips whose transcript_wav2vec is empty (NaN in the table)
    assert apply_asr_evidence("Hij zag den man.", float("nan")) == ("Hij zag den man.", 0)
    assert apply_asr_evidence("Hij zag den man.", None) == ("Hij zag den man.", 0)


def test_mijnheer_follows_what_was_heard():
    assert apply_asr_evidence("Goeden dag, meneer Stastok.", "goeden dag mijnheer stastok") == ("Goeden dag, mijnheer Stastok.", 1)
    assert apply_asr_evidence("Goeden dag, mijnheer Stastok.", "goeden dag meneer stastok") == ("Goeden dag, meneer Stastok.", 1)
    assert apply_asr_evidence("Goeden dag, mijnheer Stastok.", "goeden dag mijnheer stastok") == ("Goeden dag, mijnheer Stastok.", 0)


if __name__ == "__main__":
    tests = [(name, fn) for name, fn in sorted(globals().items()) if name.startswith("test_")]
    for name, fn in tests:
        fn()
        print("ok", name)
    print(f"{len(tests)} tests passed")
