"""Bring pre-1947 Dutch book spelling in line with what the reader says.

CML-TTS Dutch is LibriVox readings of old books, so the transcripts carry spellings that
make espeak-ng phonemise something the reader did not say. Only changes that alter the
phonemes are made; spellings that sound the same (zoo, groote, oogen) are left alone.

1. Final -sch and its inflections lost the "ch" in the 1934 reform and were never
   pronounced with it: mensch, menschen, Fransche, wenscht, tusschen become mens, mensen,
   Franse, wenst, tussen. The modern adjective ending -isch (logisch, Belgische) stays.
2. Circumflex contractions: zoû, weêr, neêr, elkaâr become zou, weer, neer, elkaar.
3. "y" written for "ij" in a closed set of words: hy, zy, my, wy, gy, by.
4. Elision apostrophes on articles and possessives: een', zijn', mijn'.
5. "sch" before a consonant inside a word, where a word in -sch is the first part of a
   compound: Engelschman, vischmarkt become Engelsman, vismarkt. Not before "r"
   (beschrijven) and not at the start of a word (German names).
6. A closed list of words that the recognisers hear differently from how espeak-ng reads
   the old spelling, found with scripts/mine_spelling.py on the transcripts of 28,000
   clips: pleizier is said plezier, nauwlijks nauwelijks, moeielijk moeilijk; teekenen and
   vreeselijk get a wrong vowel or consonant from espeak-ng that tekenen and vreselijk do
   not. "mijnheer" was on this list from 22 to 27 Nov 2026 and is not a rule: Whisper
   writes "meneer" for it, but the literal corpus transcripts write "mijnheer" in 712 of
   767 places, for every reader. A rule needs a recogniser without a language model.
7. Case endings, only with evidence. Readers often say "de" where the book prints "den"
   (also dien, eene, zijne, mijne ...). `apply_asr_evidence` swaps such a word for the form
   the speech recogniser heard, and only for the pairs in CASE_PAIRS.

    python scripts/textnorm_nl.py "De menschen wenschten eene Fransche flesch."
"""
import difflib
import re
import sys

_SUFFIX = r"(e|en|er|ere|eren|es|t|te|ten|heid|dom|elijk|elijke|elijken|elijkheid|je|jes)?"
_SCH = re.compile(rf"^(.+?)(s?)sch{_SUFFIX}$")
_SHORT_I = {"visch", "frisch", "disch", "wisch", "verfrisch", "opfrisch"}
_STEMS = [("menschen", "mensen"), ("mensch", "mens"), ("wensch", "wens"), ("tusschen", "tussen"),
          # heard differently from how espeak-ng reads the old spelling (scripts/mine_spelling.py)
          ("pleizier", "plezier"), ("nauwlijks", "nauwelijks"),
          ("moeielijk", "moeilijk"), ("teekenen", "tekenen"), ("vreeselijk", "vreselijk")]
_SCH_INNER = re.compile(r"(?<=[^\W\d_])sch(?=[bdfghjklmnpqtvwz])")
_CIRC = str.maketrans("âêîôûÂÊÎÔÛ", "aeiouAEIOU")
_Y = {"hy": "hij", "zy": "zij", "my": "mij", "wy": "wij", "gy": "gij", "by": "bij", "zyn": "zijn", "myn": "mijn"}
_APOS = {"een'", "zijn'", "mijn'", "hun'", "haar'", "uw'"}

# text form -> forms the recogniser may have heard instead
CASE_PAIRS = {
    "den": {"de"}, "dien": {"die"}, "dezen": {"deze"}, "eene": {"een"}, "eenen": {"een"},
    "geene": {"geen"}, "zijne": {"zijn"}, "mijne": {"mijn"}, "hare": {"haar"}, "uwe": {"uw"},
    "onzen": {"onze"}, "hunne": {"hun"}, "wien": {"wie"}, "welken": {"welke"}, "zulken": {"zulke"},
    # not a case ending, but the same kind of decision: said either way, so the word follows
    # what a recogniser without a language model wrote for this clip
    "mijnheer": {"meneer"}, "meneer": {"mijnheer"},
}

_WORD = re.compile(r"[^\W\d_]+'?", re.UNICODE)


def _match_case(src, out):
    if src.isupper() and len(src) > 1:
        return out.upper()
    if src[:1].isupper():
        return out[:1].upper() + out[1:]
    return out


def modernise_word(word):
    low = word.lower()
    out = low
    if low in _APOS:
        out = low[:-1]
    out = out.translate(_CIRC)
    out = _Y.get(out, out)
    for old, new in _STEMS:
        out = out.replace(old, new)
    out = _SCH_INNER.sub("s", out)
    m = _SCH.match(out)
    if m and len(out) >= 4:
        stem, s, suf = m.group(1), m.group(2), m.group(3) or ""
        # -isch after a consonant is the living adjective ending; after a vowel the "i"
        # belongs to a diphthong (gedruisch, eisch, kuisch) and the word is old spelling
        adjective_isch = (stem.endswith("i") and not s and (stem + "sch") not in _SHORT_I
                          and len(stem) >= 2 and stem[-2] not in "aeiouy")
        if not adjective_isch:
            out = stem + s + "s" + suf
    return _match_case(word, out) if out != low else word


def modernise(text):
    return _WORD.sub(lambda m: modernise_word(m.group(0)), text)


def _tokens(s):
    if not isinstance(s, str):      # a clip without a corpus transcript (NaN in the table)
        return []
    return re.sub(r"[^\w\s']", " ", s.lower()).split()


def apply_asr_evidence(text, asr):
    """Replace a case-inflected word by the form the recogniser heard (CASE_PAIRS only)."""
    words = [(m.start(), m.end(), m.group(0)) for m in _WORD.finditer(text)]
    tw, aw = [w.lower() for _, _, w in words], _tokens(asr)
    edits = []
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(a=tw, b=aw, autojunk=False).get_opcodes():
        if op == "replace" and i2 - i1 == j2 - j1:
            for k in range(i2 - i1):
                if aw[j1 + k] in CASE_PAIRS.get(tw[i1 + k], ()):
                    s, e, w = words[i1 + k]
                    edits.append((s, e, _match_case(w, aw[j1 + k])))
    for s, e, new in reversed(edits):
        text = text[:s] + new + text[e:]
    return text, len(edits)


if __name__ == "__main__":
    for line in sys.argv[1:] or sys.stdin:
        print(modernise(line.rstrip("\n")))
