"""CPU real-time factor of Piper voices.

For every voice in voices/, synthesise the sentences in data/test_sentences_nl.txt and
report wall seconds per second of audio (RTF, lower is better), time to first audio
chunk, and model size, at 1 thread and at all threads. Writes reports/rtf.json.

    python scripts/bench_rtf.py --threads 1 --threads 0   # 0 = onnxruntime default (all)
"""
import argparse
import json
import os
import platform
import time

import onnxruntime as ort
from piper import PiperVoice

from common import DATA, REPORTS, VOICES


def load_voice(path, threads):
    voice = PiperVoice.load(path)
    so = ort.SessionOptions()
    if threads:
        so.intra_op_num_threads = threads
        so.inter_op_num_threads = 1
    session = ort.InferenceSession(str(path), sess_options=so, providers=["CPUExecutionProvider"])
    object.__setattr__(voice, "session", session)
    return voice


def bench(voice, sentences):
    wall = audio = 0.0
    first = []
    for s in sentences:
        t0 = time.perf_counter()
        got_first = False
        for chunk in voice.synthesize(s):
            if not got_first:
                first.append(time.perf_counter() - t0)
                got_first = True
            audio += len(chunk.audio_float_array) / chunk.sample_rate
        wall += time.perf_counter() - t0
    return wall, audio, sum(first) / len(first)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, action="append", default=[])
    ap.add_argument("--voices-dir", default=str(VOICES))
    ap.add_argument("--sentences", default=str(DATA / "test_sentences_nl.txt"))
    ap.add_argument("--n", type=int, default=0, help="limit sentence count")
    a = ap.parse_args()
    threads = a.threads or [1, 0]
    sentences = [l.strip() for l in open(a.sentences, encoding="utf-8") if l.strip()]
    if a.n:
        sentences = sentences[: a.n]
    results = []
    cpu = platform.processor() or os.popen("lscpu | grep 'Model name' | cut -d: -f2").read().strip()
    print(f"cpu: {cpu}, {os.cpu_count()} logical cores, {len(sentences)} sentences\n")
    print(f"{'voice':26s} {'thr':>4s} {'MB':>6s} {'audio s':>8s} {'wall s':>7s} {'RTF':>6s} {'first ms':>9s}")
    for onnx in sorted(os.listdir(a.voices_dir)):
        if not onnx.endswith(".onnx"):
            continue
        path = os.path.join(a.voices_dir, onnx)
        mb = os.path.getsize(path) / 1e6
        for thr in threads:
            voice = load_voice(path, thr)
            bench(voice, sentences[:3])  # warm-up
            wall, audio, first = bench(voice, sentences)
            r = dict(voice=onnx[:-5], threads=thr or os.cpu_count(), size_mb=round(mb, 1),
                     audio_s=round(audio, 2), wall_s=round(wall, 2), rtf=round(wall / audio, 4),
                     first_chunk_ms=round(first * 1000, 1))
            results.append(r)
            print(f"{r['voice']:26s} {r['threads']:4d} {mb:6.1f} {audio:8.1f} {wall:7.2f} {r['rtf']:6.3f} {r['first_chunk_ms']:9.1f}")
    REPORTS.mkdir(exist_ok=True)
    json.dump(dict(cpu=cpu, cores=os.cpu_count(), sentences=len(sentences), results=results),
              open(REPORTS / "rtf.json", "w"), indent=1)
    print("\nwrote", REPORTS / "rtf.json")


if __name__ == "__main__":
    main()
