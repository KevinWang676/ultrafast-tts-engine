"""The fixed noise of the CosyVoice3 checkpoint's reference implementation.

Upstream draws the initial state of the flow ODE and the excitation noise of the vocoder once, while constructing the
model, from torch's global generator.  Any draw would do, but using the same one makes the engine's output directly
comparable, so this replays the draws in construction order: seed 0, flow noise, initialisation of the flow's remaining
layers and of the f0 predictor, vocoder noise.
"""

from __future__ import annotations

import torch

SECONDS = 300  # length of upstream's buffers


def reference_noise() -> tuple[torch.Tensor, torch.Tensor]:
    """(flow [1, 80, frames], excitation [samples, 9]) on the CPU.  (Upstream also draws noise for the unvoiced part,
    but never uses it.)"""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        flow = torch.randn([1, 80, 50 * SECONDS])
        torch.nn.Embedding(6561, 80)
        torch.nn.Linear(192, 80)
        for inp, kernel in ((80, 4), (512, 3), (512, 3), (512, 3), (512, 3)):
            torch.nn.Conv1d(inp, 512, kernel)
        torch.nn.Linear(512, 1)
        torch.rand(1, 9)
        excitation = torch.rand(1, SECONDS * 24000, 9)[0]
    return flow, excitation
