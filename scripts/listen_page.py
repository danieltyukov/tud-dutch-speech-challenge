#!/usr/bin/env python
"""A page to compare voices by ear: one row per sentence, one column per voice.

    python scripts/listen_page.py reports/listen

Expects reports/listen/sentences.txt (one text per line) and one folder per voice or
setting holding 0001.wav, 0002.wav and so on, as scripts/synthesize.py writes them. Writes
index.html next to them; open it in a browser. Folder names become the column headings
(underscores turn into line breaks), in alphabetical order.
"""
import html
import sys
from pathlib import Path

PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Listening comparison</title>
<style>
:root {{ --bg: #fbfbfa; --fg: #1c1c1a; --muted: #6b6b66; --line: #dcdcd6; --head: #f1f1ec; }}
@media (prefers-color-scheme: dark) {{
  :root {{ --bg: #161615; --fg: #ecece7; --muted: #a0a09a; --line: #34342f; --head: #20201e; }}
}}
body {{ margin: 0; padding: 24px 16px 48px; background: var(--bg); color: var(--fg);
       font: 15px/1.45 Inter, system-ui, sans-serif; }}
h1 {{ font-size: 20px; margin: 0 0 4px; }}
p {{ margin: 0 0 18px; color: var(--muted); max-width: 70ch; }}
.wrap {{ overflow-x: auto; }}
table {{ border-collapse: collapse; }}
th, td {{ border-bottom: 1px solid var(--line); padding: 10px 12px; vertical-align: top; text-align: left; }}
thead th {{ position: sticky; top: 0; background: var(--head); font-weight: 600; font-size: 13px; white-space: nowrap; }}
td.text {{ min-width: 260px; max-width: 340px; }}
td.text span {{ color: var(--muted); font-variant-numeric: tabular-nums; margin-right: 6px; }}
audio {{ width: 210px; height: 34px; }}
</style></head><body>
<h1>Listening comparison</h1>
<p>{count} sentences, {columns} voices or settings. Each row is one sentence; play across a row to compare.</p>
<div class="wrap"><table>
<thead><tr><th>Sentence</th>{head}</tr></thead>
<tbody>
{rows}
</tbody></table></div>
</body></html>
"""


def main():
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    root = Path(sys.argv[1])
    sentences = [l.strip() for l in (root / "sentences.txt").read_text(encoding="utf-8").splitlines() if l.strip()]
    voices = sorted(d.name for d in root.iterdir() if d.is_dir() and any(d.glob("*.wav")))
    if not voices:
        raise SystemExit(f"no folders with wav files under {root}")
    head = "".join(f"<th>{html.escape(v).replace('_', '<br>')}</th>" for v in voices)
    rows = []
    for i, text in enumerate(sentences, start=1):
        cells = []
        for v in voices:
            wav = root / v / f"{i:04d}.wav"
            cells.append(f'<td><audio controls preload="none" src="{html.escape(v)}/{wav.name}"></audio></td>'
                         if wav.exists() else "<td></td>")
        rows.append(f'<tr><td class="text"><span>{i}</span>{html.escape(text)}</td>{"".join(cells)}</tr>')
    out = root / "index.html"
    out.write_text(PAGE.format(count=len(sentences), columns=len(voices), head=head, rows="\n".join(rows)),
                   encoding="utf-8")
    print("wrote", out)


if __name__ == "__main__":
    main()
