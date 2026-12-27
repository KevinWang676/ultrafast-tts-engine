"""The language model in PyTorch for many sentences at a time, and the data of the training scripts.

VOICES.pt (voices.py) is {split: latents [n, 32, 1280] in fp16}.  CORPUS.pt (corpus.py) is a list of sentences:
{"ids": tokens of the text, "voices": numbers of the voices, whose latents are averaged, "split": of these voices,
"seed", "master": whether the rules of upstream's master branch apply, "tokens": what the model says, with the end}.
"""

from __future__ import annotations

import random
import sys
from collections.abc import Iterator
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tests.reference import GPT as Reference  # noqa: E402
from tests.reference import HEADS, LAYERS, START, STOP, D, V, eight_bits, noise  # noqa: E402, F401

PLACES = 803  # position embeddings of the speech


def rms(x: torch.Tensor) -> torch.Tensor:
    return x * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + 1e-6)


def first_place(master: bool) -> int:
    """Position embedding of the first token of speech"""
    return 1 if master else 2


class Teacher(Reference):
    def __init__(self, model_dir: str, dtype: torch.dtype = torch.float32):
        weights = torch.load(f"{model_dir}/gpt.pth", map_location="cpu", weights_only=True, mmap=True)
        super().__init__(weights.get("model", weights))
        self.w, self.dtype = {k: v.to(dtype) for k, v in self.w.items()}, dtype

    def prompts(self, batch: list[dict], voices: dict[str, torch.Tensor], change=lambda x: x) -> list[torch.Tensor]:
        """Everything in front of the first token of speech, for each sentence [n, D].  change: is applied to the
        latents"""
        out = []
        for s in batch:
            latents = change(voices[s["split"]][s["voices"]].float().mean(0))
            out.append(super().prompt(latents.to(self.dtype), s["ids"], not s["master"]).to(self.dtype))
        return out

    def product(self, x: torch.Tensor, name: str) -> torch.Tensor:
        return x @ self.w[name + ".weight"] + self.w[name + ".bias"]

    def kept(self, x: torch.Tensor) -> torch.Tensor:
        """Keys or values as the attention sees them"""
        return x

    def norm(self, x: torch.Tensor, name: str) -> torch.Tensor:
        return F.layer_norm(x, (D,), self.w[name + ".weight"], self.w[name + ".bias"], 1e-5)

    def layers(
        self, x: torch.Tensor, cache=None, at: int = 0, mask: torch.Tensor | None = None
    ) -> Iterator[torch.Tensor]:
        """x [B, T, D] -> what every layer hands on.  cache [LAYERS, 2, B, HEADS, positions, 64]: has what lies before
        the position `at` and gets the rest.  mask [B, 1, T, at + T]: what each position sees; everything up to itself
        if None"""
        B, T, _ = x.shape
        for i in range(LAYERS):
            p = f"gpt.h.{i}."
            q, k, v = (
                z.view(B, T, HEADS, D // HEADS).transpose(1, 2)
                for z in self.product(self.norm(x, p + "ln_1"), p + "attn.c_attn").split(D, -1)
            )
            k, v = self.kept(k), self.kept(v)
            if cache is not None:
                cache[i][0][:, :, at : at + T], cache[i][1][:, :, at : at + T] = k, v
                k, v = cache[i][0][:, :, : at + T], cache[i][1][:, :, : at + T]
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=mask is None)
            x = x + self.product(y.transpose(1, 2).reshape(B, T, D), p + "attn.c_proj")
            y = F.gelu(self.product(self.norm(x, p + "ln_2"), p + "mlp.c_fc"), approximate="tanh")
            x = x + self.product(y, p + "mlp.c_proj")
            yield x

    def head(self, x: torch.Tensor) -> torch.Tensor:
        return x @ self.w["mel_head.weight"].T


def law(logits: torch.Tensor, seen: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The sampling rule of upstream: probabilities of the 30 best tokens, not normalised, and which ones they are.
    seen [..., V]: tokens that the repetition penalty hits"""
    penalty = torch.where(seen, 10.0, 1.0).to(logits.dtype)
    x = (logits * torch.where(logits > 0, 1 / penalty, penalty)).float()
    top, ids = x.topk(30, -1)
    p = top.softmax(-1)
    return p * (p.cumsum(-1) - p < 0.7998046875), ids


def load(what: str) -> list[dict]:
    """what: corpora, with commas between them.  Without the shortest sentences"""
    return [s for path in what.split(",") for s in torch.load(path, weights_only=True) if len(s["tokens"]) > 12]


def batches(data: list[dict], tokens: int, rng: random.Random | None = None) -> list[list[dict]]:
    """Sentences of similar length together, so many that a batch has about `tokens` positions; with rng in random
    order"""

    def size(s: dict) -> int:
        return len(s["ids"]) + len(s["tokens"]) + 36

    out, now = [], []
    for s in sorted(data, key=lambda s: size(s) + (rng.random() * 12 if rng else 0)):
        if now and size(s) * (len(now) + 1) > tokens:
            out.append(now)
            now = []
        now.append(s)
    out.append(now)
    if rng:
        rng.shuffle(out)
    return out


# ---- weights with few bits -----------------------------------------------------------------------
def gptq(
    w: torch.Tensor, inputs: torch.Tensor, bits: int, damp: float, block: int = 64
) -> tuple[torch.Tensor, torch.Tensor]:
    """Rounds the weights one after another, and makes each error good with the weights that follow (GPTQ, arXiv
    2210.17323).  w [out, in], inputs [in, in]: mean of x xT over the inputs x -> codes uint8 [out, in], scales fp16
    [out, in / block].  The blocks come in the order of their energy, and so do the weights within them; a block has its
    own scale, which is chosen when the errors of all blocks before are known."""
    n, most = w.shape[1], 2 ** (bits - 1) - 1
    H, W = inputs.clone().float(), w.T.float().clone()
    energy = H.diagonal().clone()
    unused = energy == 0
    H.diagonal()[unused], energy[unused], W[unused] = 1.0, 1.0, 0.0
    order = energy.view(-1, block).sum(1).argsort(descending=True)
    place = torch.cat(
        [b * block + energy[b * block : (b + 1) * block].argsort(descending=True) for b in order.tolist()]
    )
    H, W = H[place][:, place], W[place]
    H.diagonal().add_(damp * H.diagonal().mean())
    U = torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(H.double())).float(), upper=True)
    codes = torch.zeros_like(W, dtype=torch.uint8)
    scales = torch.zeros(n // block, W.shape[1], device=W.device)
    for b, a in enumerate(range(0, n, block)):
        x, weight = W[a : a + block], (1 / U.diagonal()[a : a + block]).square()[:, None]  # what an error costs
        top, best, s = x.abs().amax(0).clamp_min(1e-9), torch.inf, 0
        for share in torch.linspace(1.0, 0.6, 21).tolist():
            t = (top * share / most).half().float().clamp_min(2.0**-24)
            error = (((x / t).round().clamp(-most, most) * t - x).square() * weight).sum(0)
            s, best = torch.where(error < best, t, s), torch.minimum(error, torch.as_tensor(best, device=W.device))
        scales[order[b]] = s
        errors = torch.zeros_like(x)
        for i in range(a, a + block):
            code = (W[i] / s).round().clamp(-most, most)
            errors[i - a] = (W[i] - code * s) / U[i, i]
            codes[place[i]] = (code + most + 1).to(torch.uint8)
            W[i + 1 : a + block] -= U[i, i + 1 : a + block, None] * errors[i - a]
        W[a + block :] -= U[a : a + block, a + block :].T @ errors
    return codes.T.contiguous(), scales.T.half().contiguous()


def values(codes: torch.Tensor, scales: torch.Tensor, bits: int, block: int = 64) -> torch.Tensor:
    return ((codes.float() - 2 ** (bits - 1)).unflatten(1, (-1, block)) * scales.float()[..., None]).flatten(1)
