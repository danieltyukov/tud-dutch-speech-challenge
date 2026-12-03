#!/usr/bin/env python
"""Automated listening: what a Dutch ear would check, as far as public models can do it.

Whisper WER and the MOS predictors leave three things to a listener. Whisper repairs what
it hears with its language model, so a slightly wrong vowel still gives the right word.
The MOS predictors were trained on English ratings. And none of them says anything about
rhythm and melody. This script adds three checks that do not have those gaps. The first
two use one Dutch recogniser that writes letters straight from the sound, without a
language model (jonatasgrosman/wav2vec2-large-xlsr-53-dutch, wav2vec 2.0 with CTC).

1. Fit. How probable the sentence is under the recogniser, given the audio: the negative
   log-likelihood per letter (`fit_nll`, lower is better). It is a continuous score, so it
   moves before a letter flips: a vowel that is slightly off costs something here and
   nothing in an error count.
2. Literal transcript. What the recogniser writes is compared with the text letter by
   letter (`lit_cer`) and after both are turned into phonemes by espeak-ng (`lit_per`,
   blind to old spelling). The phoneme comparison also lists which sounds come out as
   which, per thousand phonemes.
3. Prosody against the human reading of the same sentence (--baseline): speaking time,
   pauses inside the sentence, and how far the pitch moves (standard deviation in
   semitones). A voice that reads faster, never pauses or speaks flatter than the readers
   shows up here.

The recogniser makes errors on human speech too, and the test sentences come from old
books whose spelling it does not write. So every number is read against the same number
for the human recordings of the same sentences, never on its own.

A phoneme recogniser was tried first (facebook/wav2vec2-lv-60-espeak-cv-ft, many
languages, espeak labels). On six clips of a Dutch reader it was wrong on 46 percent of the phonemes
where the Dutch letter recogniser is wrong on 2 percent of the letters, so it is not used.

Folders hold NNNN.wav and the transcripts.json of scripts/eval_wer.py, or clips named by
their id (the text then comes from data/curation/candidates.parquet).

    python scripts/eval_listening.py reports/wer200/reference reports/wer200/nl_NL-pim-medium \
        --baseline reports/wer200/reference --out listening200.json
    python scripts/eval_listening.py data/curation/wav/1724 data/curation/wav-sidon/1724 \
        --like data/curation/wav-sidon/1724 --baseline data/curation/wav/1724 --limit 150

Writes reports/listening.json (--out) and keeps the rows of earlier calls. The models come
from the Hugging Face cache (HF_HOME); the first run needs internet.
"""
import argparse
import collections
import json
import re
import unicodedata
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import jiwer
import librosa
import numpy as np
import torch

from common import DATA, REPORTS

LITERAL_MODEL = "jonatasgrosman/wav2vec2-large-xlsr-53-dutch"
SR = 16000
_DROP = str.maketrans("", "", "ˈˌ ‿͡|_.,;:!?-'\"")
_espeak = None


def clean_phones(s):
    return unicodedata.normalize("NFC", s).translate(_DROP).replace("g", "ɡ")


def phonemes(text):
    """The phonemes espeak-ng (Dutch) gives for a text, as Piper's training sees them."""
    global _espeak
    if _espeak is None:
        from piper.phonemize_espeak import EspeakPhonemizer
        _espeak = EspeakPhonemizer()
    plain = re.sub(r"[^\w\s']", " ", unicodedata.normalize("NFKC", text).lower())
    return clean_phones("".join("".join(s) for s in _espeak.phonemize("nl", re.sub(r"\s+", " ", plain).strip())))


def letters(text):
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s']", " ", unicodedata.normalize("NFKC", text).lower())).strip()


class Ctc:
    """A wav2vec2 CTC model with its own greedy decoding (no tokenizer, no language model)."""

    def __init__(self, name, device):
        from huggingface_hub import hf_hub_download
        from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2ForCTC

        self.vocab = json.load(open(hf_hub_download(name, "vocab.json"), encoding="utf-8"))
        self.tok = {i: t for t, i in self.vocab.items()}
        self.skip = {i for t, i in self.vocab.items() if t in ("<pad>", "<s>", "</s>", "<unk>", "[PAD]", "[UNK]")}
        self.fe = Wav2Vec2FeatureExtractor.from_pretrained(name)
        self.model = Wav2Vec2ForCTC.from_pretrained(name).to(device).eval()
        self.blank = self.model.config.pad_token_id
        self.device = device

    @torch.inference_mode()
    def __call__(self, wav, text=None):
        """The letters heard, and the negative log-likelihood per letter of `text` given the audio."""
        x = self.fe(wav, sampling_rate=SR, return_tensors="pt", padding=True)
        mask = x.get("attention_mask")
        logits = self.model(x.input_values.to(self.device), attention_mask=None if mask is None else mask.to(self.device)).logits[0]
        out, prev = [], None
        for i in logits.argmax(-1).tolist():
            if i != prev and i not in self.skip:
                out.append(self.tok[i])
            prev = i
        nll = None
        if text:
            ids = [self.vocab["|" if c == " " else c] for c in text if ("|" if c == " " else c) in self.vocab]
            if ids and len(ids) < logits.shape[0]:
                loss = torch.nn.functional.ctc_loss(
                    logits.log_softmax(-1).unsqueeze(1).float().cpu(), torch.tensor([ids]), torch.tensor([logits.shape[0]]),
                    torch.tensor([len(ids)]), blank=self.blank, reduction="sum", zero_infinity=True)
                nll = float(loss) / len(ids)
        return "".join(out).replace("|", " "), nll


def prosody(path):
    """Speaking time, pauses inside the utterance and pitch movement of one file."""
    y, _ = librosa.load(path, sr=SR)
    if len(y) < SR // 4:
        return None
    hop = 160
    rms = librosa.feature.rms(y=y, frame_length=400, hop_length=hop)[0]
    db = 20 * np.log10(np.maximum(rms, 1e-7) / max(rms.max(), 1e-7))
    loud = np.flatnonzero(db > -40)
    if len(loud) < 10:
        return None
    a, b = loud[0], loud[-1] + 1
    quiet = db[a:b] <= -40
    runs, n = [], 0
    for q in quiet:
        if q:
            n += 1
        else:
            if n:
                runs.append(n)
            n = 0
    pauses = [r * hop / SR for r in runs if r * hop / SR >= 0.15]
    f0, voiced, _ = librosa.pyin(y[a * hop:b * hop], fmin=60, fmax=420, sr=SR, frame_length=1024, hop_length=hop)
    f0 = f0[voiced & np.isfinite(f0)]
    semi = 12 * np.log2(f0 / np.median(f0)) if len(f0) > 20 else np.array([np.nan])
    return dict(speech_s=(b - a) * hop / SR, lead_s=a * hop / SR, pauses=len(pauses), pause_s=float(sum(pauses)),
                f0_median=float(np.median(f0)) if len(f0) else float("nan"), f0_sd_semitones=float(np.std(semi)),
                voiced_share=float(len(f0) / max(b - a, 1)))


def texts_for(folder, files):
    t = folder / "transcripts.json"
    if not t.exists() and all(f.stem.isdigit() for f in files):
        # scripts/eval_wer.py numbers the sentences the same way in every folder of one run;
        # the folder of the human recordings can lack the file when its row was kept from an earlier run
        others = sorted(folder.parent.glob("*/transcripts.json"))
        t = others[0] if others else t
    if t.exists():
        refs = [r["ref"] for r in json.load(open(t, encoding="utf-8"))]
        return {f.name: refs[int(f.stem)] for f in files if f.stem.isdigit() and int(f.stem) < len(refs)}
    import pandas as pd
    from textnorm_nl import apply_asr_evidence, modernise

    c = pd.read_parquet(DATA / "curation" / "candidates.parquet", columns=["id", "text", "transcript_wav2vec"])
    c = c[c.id.isin({f.stem for f in files})]
    return {f"{r.id}.wav": modernise(apply_asr_evidence(r.text, r.transcript_wav2vec)[0]) for r in c.itertuples()}


def errors(ref, hyp, table=None):
    """Edit distance over the reference length; substitutions and deletions are counted per symbol in `table`."""
    if not ref:
        return None
    if not hyp:
        return 1.0
    out = jiwer.process_characters(ref, hyp)
    if table is not None:
        for ch in out.alignments[0]:
            if ch.type == "substitute":
                for k in range(ch.ref_end_idx - ch.ref_start_idx):
                    table[(ref[ch.ref_start_idx + k], hyp[ch.hyp_start_idx + k])] += 1
            elif ch.type == "delete":
                for k in range(ch.ref_start_idx, ch.ref_end_idx):
                    table[(ref[k], "")] += 1
    return out.cer


def label(d):
    """reference, nl_NL-x-medium, or wav-sidon/1724 for a folder of clips named by reader."""
    return d.name if not d.name.isdigit() else "/".join(d.parts[-2:])


def mean(v):
    v = [x for x in v if x is not None and np.isfinite(x)]
    return round(float(np.mean(v)), 4) if v else None


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("folders", nargs="+")
    ap.add_argument("--baseline", help="folder with the human recordings of the same files, for the prosody ratios")
    ap.add_argument("--like", help="score only files that also exist in this folder")
    ap.add_argument("--limit", type=int, help="at most this many files per folder, evenly spread")
    ap.add_argument("--out", default="listening.json", help="file name under reports/")
    ap.add_argument("--no-prosody", action="store_true")
    ap.add_argument("--workers", type=int, default=4, help="processes for the pitch tracking")
    ap.add_argument("--threads", type=int, default=8)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    out_path = REPORTS / a.out
    res = json.load(open(out_path)) if out_path.exists() else {}
    literal = Ctc(LITERAL_MODEL, device)
    folders = [Path(f) for f in a.folders]
    if a.baseline and Path(a.baseline) not in folders:
        folders.insert(0, Path(a.baseline))

    detail = {}
    for d in folders:
        files = sorted(d.glob("*.wav"))
        if a.like:
            keep = {p.name for p in Path(a.like).glob("*.wav")}
            files = [f for f in files if f.name in keep]
        if a.limit and len(files) > a.limit:
            files = [files[i] for i in np.linspace(0, len(files) - 1, a.limit).round().astype(int)]
        texts = texts_for(d, files)
        files = [f for f in files if f.name in texts]
        if not files:
            print(f"{d}: no files with a text, skipped")
            continue
        confusion, rows, n_ref = collections.Counter(), {}, 0
        for f in files:
            wav, _ = librosa.load(f, sr=SR)
            ref_ph, ref_txt = phonemes(texts[f.name]), letters(texts[f.name])
            heard, nll = literal(wav, ref_txt)
            lit = letters(heard)
            n_ref += len(ref_ph)
            rows[f.name] = dict(fit_nll=nll, lit_cer=errors(ref_txt, lit),
                                lit_per=errors(ref_ph, phonemes(lit) if lit else "", confusion), n_phones=len(ref_ph), heard=lit)
        if not a.no_prosody:
            with ProcessPoolExecutor(a.workers) as ex:
                for f, p in zip(files, ex.map(prosody, [str(f) for f in files], chunksize=4)):
                    if p:
                        p["phones_per_s"] = rows[f.name]["n_phones"] / p["speech_s"]
                        rows[f.name].update(p)
        detail[str(d)] = rows
        keys = ["fit_nll", "lit_cer", "lit_per", "speech_s", "pauses", "pause_s", "phones_per_s", "f0_median",
                "f0_sd_semitones", "lead_s"]
        row = dict(n=len(files), **{k: mean([r.get(k) for r in rows.values()]) for k in keys})
        worst = [(f"{r}>{h or '-'}", round(1000 * c / n_ref, 2)) for (r, h), c in confusion.most_common(25)]
        row["confusions_per_1000"] = dict(worst)
        res[str(d)] = row
        print(f"{label(d):55s} n {row['n']:4d}  fit {row['fit_nll']}  literal cer {row['lit_cer']} per {row['lit_per']}  "
              f"rate {row['phones_per_s']}  pauses {row['pauses']}  f0 sd {row['f0_sd_semitones']}", flush=True)

    base = detail.get(str(Path(a.baseline))) if a.baseline else None
    if base:
        for d, rows in detail.items():
            common = [n for n in rows if n in base and "speech_s" in rows[n] and "speech_s" in base[n]]
            if not common:
                continue
            def ratio(k):
                """Geometric mean over the sentences of this folder's value divided by the baseline's."""
                r = [rows[n][k] / base[n][k] for n in common
                     if np.isfinite(rows[n].get(k, np.nan)) and np.isfinite(base[n].get(k, np.nan))
                     and rows[n][k] > 0 and base[n][k] > 0]
                return round(float(np.exp(np.mean(np.log(r)))), 4) if r else None

            res[d].update(
                vs_baseline_n=len(common),
                speech_time_ratio=ratio("speech_s"),
                f0_sd_ratio=ratio("f0_sd_semitones"),
                pauses_minus_baseline=mean([rows[n]["pauses"] - base[n]["pauses"] for n in common]),
                fit_nll_minus_baseline=mean([rows[n]["fit_nll"] - base[n]["fit_nll"] for n in common
                                             if rows[n]["fit_nll"] is not None and base[n]["fit_nll"] is not None]),
            )
        # the sounds a folder gets wrong more often than the baseline does
        bc = res[str(Path(a.baseline))]["confusions_per_1000"]
        for d in detail:
            mine = res[d]["confusions_per_1000"]
            extra = sorted(((k, round(v - bc.get(k, 0.0), 2)) for k, v in mine.items()), key=lambda kv: -kv[1])
            res[d]["confusions_above_baseline"] = dict(extra[:10])

    out_path.parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(out_path, "w"), indent=1, ensure_ascii=False)
    detail_path = out_path.with_suffix(".detail.json")
    kept = json.load(open(detail_path, encoding="utf-8")) if detail_path.exists() else {}
    json.dump({**kept, **detail}, open(detail_path, "w", encoding="utf-8"), ensure_ascii=False)
    print("\nwrote", out_path)
    if base:
        print(f"\n{'against ' + label(Path(a.baseline)):55s} {'fit nll':>8s} {'fit +/-':>8s} {'literal per':>12s} {'time ratio':>11s} {'f0 sd ratio':>12s} {'pauses +/-':>11s}")
        for d in detail:
            r = res[d]
            print(f"{label(Path(d)):55s} {r['fit_nll']!s:>8} {r.get('fit_nll_minus_baseline')!s:>8} {r['lit_per']!s:>12} "
                  f"{r.get('speech_time_ratio')!s:>11} {r.get('f0_sd_ratio')!s:>12} {r.get('pauses_minus_baseline')!s:>11}")


if __name__ == "__main__":
    main()
