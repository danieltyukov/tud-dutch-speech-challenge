# Contributing

The voice in this repository is a fixed entry for the Dutch Speech Challenge 2027: the tag
`submission-2027-01` names the submitted code and does not move after the submission.
Fixes to the scripts, the documentation and the website are welcome on `main`.

- Words the voice gets wrong are useful to report, with the exact text
  (issue form "Pronunciation or audio problem").
- The tests of the data pipeline run without a GPU (packages in `.github/workflows/ci.yml`): `python tests/test_textnorm_nl.py`,
  `python tests/test_edge_words.py` and `python tests/test_repair_text.py`. The other three
  need the training environment of [docs/reproduce.md](docs/reproduce.md).
- The Python requirement files record the environments that were used. Please do not raise
  versions in them without rerunning the step they belong to.
- A changed number needs the script that produced it and its output in `reports/`.

Contributions are accepted under the licence of the repository, GPL-3.0-or-later.
