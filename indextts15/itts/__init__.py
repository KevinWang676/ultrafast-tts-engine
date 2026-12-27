"""Inference engine for IndexTTS 1.5."""

import torch

__version__ = "1.0.0"

# By default PyTorch lets cuDNN run fp32 convolutions in TF32, i.e. with inputs rounded to a 10-bit mantissa.  Every
# stage of the engine chooses its precision explicitly, so fp32 has to mean fp32.
torch.backends.cudnn.allow_tf32 = False
torch.backends.cuda.matmul.allow_tf32 = False
