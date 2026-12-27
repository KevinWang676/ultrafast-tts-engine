"""The calibrated 8-bit weights of the language model in a small file (assets/rounding.pt).

training/rounding.py chooses for every weight an integer near its exact value, such that the errors of the products make
up for each other.  Nearly always that is one of the two integers next to it.  The file says by how much each one
differs from the lower of the two, which takes little more than one bit, and has the scales of all blocks of 64
weights."""

from __future__ import annotations

import zlib
from collections.abc import Iterator

import numpy as np
import torch

BLOCK, ZERO = 64, 128


def _floor(exact: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """exact [out, in], scales [out, in / 64] (fp16) -> the codes below, int32 [out, in]"""
    out, n = exact.shape
    return torch.floor(exact.float().view(out, n // BLOCK, BLOCK) / scales.float()[..., None]).view(out, n).int() + ZERO


def compress(exact: torch.Tensor, codes: torch.Tensor, scales: torch.Tensor) -> dict:
    d = codes.int() - _floor(exact, scales) + 1  # 0 ... 3, with few exceptions
    odd = ((d < 0) | (d > 3)).flatten().nonzero()[:, 0]
    two = d.flatten().clamp(0, 3).to(torch.uint8).view(-1, 4)
    packed = two[:, 0] | two[:, 1] << 2 | two[:, 2] << 4 | two[:, 3] << 6
    z = zlib.compressobj(9, zlib.DEFLATED, 15, 9, zlib.Z_HUFFMAN_ONLY)  # there is nothing that repeats
    return {
        "shape": tuple(codes.shape),
        "scales": scales.half().cpu(),
        "steps": torch.frombuffer(bytearray(z.compress(packed.cpu().numpy().tobytes()) + z.flush()), dtype=torch.uint8),
        "odd": odd.int().cpu(),
        "odd_codes": codes.flatten()[odd].to(torch.uint8).cpu(),
    }


def restore(exact: torch.Tensor, small: dict) -> tuple[torch.Tensor, torch.Tensor]:
    """(codes uint8 [out, in], scales fp16 [out, in / 64]) on the device of `exact`"""
    if tuple(exact.shape) != small["shape"]:
        raise ValueError(f"the weights are not those of the rounding: {tuple(exact.shape)}, not {small['shape']}")
    packed = torch.from_numpy(np.frombuffer(zlib.decompress(small["steps"].numpy()), np.uint8).copy()).to(exact.device)
    steps = torch.stack([packed >> k & 3 for k in (0, 2, 4, 6)], -1).view(exact.shape)
    scales = small["scales"].to(exact.device)
    codes = _floor(exact, scales) + steps.int() - 1
    codes.view(-1)[small["odd"].long().to(exact.device)] = small["odd_codes"].int().to(exact.device)
    if codes.min() < 1 or codes.max() > 255:
        raise ValueError("the weights are not those of the rounding")
    return codes.to(torch.uint8), scales


def names(layers: int) -> Iterator[str]:
    for i in range(layers):
        for n in ("attn.c_attn", "attn.c_proj", "mlp.c_fc", "mlp.c_proj"):
            yield f"gpt.h.{i}.{n}.weight"
    yield "mel_head.weight"
