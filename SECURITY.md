# Security

Please report a vulnerability privately through
https://github.com/danieltyukov/tud-dutch-speech-challenge/security/advisories/new instead
of a public issue.

Training checkpoints (`.ckpt`) are Python pickles, and loading one runs code from the file.
Only load checkpoints from a source you trust, and compare the released one with the
`SHA256SUMS` file next to it on Hugging Face. The voice for inference is an ONNX file, which
does not have this problem.
