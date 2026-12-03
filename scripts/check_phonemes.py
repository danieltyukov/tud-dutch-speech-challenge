"""Show where modernising the spelling changes what espeak-ng says.

Prints old word, its phonemes, the modernised word and its phonemes, and marks the rows
where the phonemes differ. Words can be given as arguments.

    python scripts/check_phonemes.py mensch tusschen zoo eene
"""
import sys

from piper.phonemize_espeak import EspeakPhonemizer

from textnorm_nl import modernise

DEFAULT = ("mensch menschen wenscht tusschen Fransche visch frissche gedruisch logisch Belgische "
           "zoo groote oogen eene den zoû weêr elkaâr hy thans thee theater philosophie noodig zijne").split()


def main():
    p = EspeakPhonemizer()
    ph = lambda t: " ".join("".join(s) for s in p.phonemize("nl", t))
    for w in sys.argv[1:] or DEFAULT:
        m = modernise(w)
        a, b = ph(w), ph(m)
        print(f"{w:12s} {a:18s} | {m:12s} {b:18s} {'DIFF' if a != b else ''}")


if __name__ == "__main__":
    main()
