"""The draft network in a small file (assets/draft.pt).

It guesses the next tokens from what the language model computes in three of its layers.  The language model checks
every guess, so the network decides how fast a sentence is spoken, but never what is said.  Its four matrices have 4
bits, chosen such that the errors of the products make up for each other; everything else is stored in half precision.
training/draft.py trains it and describes how it works."""

from __future__ import annotations

import torch

SHAPES = {
    "fuse": (1280, 3840),
    "fc": (5120, 1280),
    "pr": (1280, 5120),
    "head": (8194, 1280),
}  # of the four matrices [out, in]
TOKENS = 8192  # the ends of a sentence are never guessed
TRUST = (0.07, 0.35, 0.55)  # what the next token of a wrong guess counts (lm_draft.h, vote)
BLOCK, ZERO, MOST = 64, 8, 7


def nearest(m: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """m [out, in] -> codes [out, in], scales [out, in / 64] with the least squared error"""
    x = m.float().unflatten(1, (-1, BLOCK))
    top, best = x.abs().amax(-1).clamp_min(1e-6), None
    for f in torch.linspace(0.5, 1.0, 26).tolist():
        s = (top * f / MOST).half().float()
        q = (x / s[..., None]).round().clamp(-MOST, MOST)
        e = (q * s[..., None] - x).square().sum(-1)
        if best is None:
            best = [e, s, q]
        else:
            w = e < best[0]
            best = [torch.where(w, e, best[0]), torch.where(w, s, best[1]), torch.where(w[..., None], q, best[2])]
    return (best[2] + ZERO).flatten(1).to(torch.uint8), best[1].half()


def values(codes: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    return ((codes.float() - ZERO).unflatten(1, (-1, BLOCK)) * scales.float()[..., None]).flatten(1)


def compress(
    net: dict[str, torch.Tensor],
    codes: dict[str, tuple[torch.Tensor, torch.Tensor]] | None = None,
    *,
    layers: tuple[int, ...],
    tau: float,
    reach: float,
    trust: tuple[float, float, float] = TRUST,
) -> dict:
    """net: weights as in training/draft.py.  codes: {matrix: (codes, scales)}, without them each weight is rounded to
    the nearest value.  layers: those of the language model that the network looks at.  tau, reach: temperature of the
    guesses, and how likely it is that the right one is among them"""
    if any(net[name + ".weight"].shape != shape for name, shape in SHAPES.items()) or len(layers) != 3:
        raise ValueError("the kernel is written for another network")
    small = {"layers": tuple(layers), "tau": float(tau), "reach": min(float(reach), 1.0), "trust": tuple(trust)}
    for name in SHAPES:
        c, scales = codes[name] if codes else nearest(net[name + ".weight"])
        c = c[:TOKENS] if name == "head" else c
        small[name] = (c[:, ::2] | c[:, 1::2] << 4).cpu().clone(), scales[: len(c)].half().cpu().clone()
    small |= {name: net[name.replace("_", ".")].half().cpu().clone() for name in ("fc_bias", "pr_bias")}
    for name, full in (("embedding", "emb.weight"), ("positions", "pos.weight")):
        small[name] = (net[full].float() * net["scale"].float()).half().cpu().clone()
    return small


def matrix(small: dict, name: str, device: str = "cuda") -> tuple[torch.Tensor, torch.Tensor]:
    """(codes uint8 [out, in], scales fp16 [out, in / 64])"""
    packed, scales = (x.to(device) for x in small[name])
    return torch.stack([packed & 15, packed >> 4], -1).flatten(1), scales
