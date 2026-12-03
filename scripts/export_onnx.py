"""Export a Piper training checkpoint to ONNX with the TorchScript exporter.

torch >= 2.9 defaults torch.onnx.export to the dynamo exporter, which cannot trace the
data-dependent shapes in the VITS decoder ("Could not guard on data-dependent
expression"). piper.train.export_onnx passes dynamic_axes, which is the TorchScript
path, so force dynamo=False and hand over to Piper's own script.

    python scripts/export_onnx.py --checkpoint last.ckpt --output-file nl_NL-x-medium.onnx
"""
import functools
import sys

import torch

_orig = torch.onnx.export
torch.onnx.export = functools.partial(_orig, dynamo=False)

from piper.train.export_onnx import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
