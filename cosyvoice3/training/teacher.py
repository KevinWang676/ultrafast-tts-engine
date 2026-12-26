"""The language model in PyTorch, for the scripts that look into it and for benchmarks/failures.py.

In fp32 it predicts what upstream's own code predicts, up to a KL divergence of 10^-11 (tests/test_training.py).
"""

import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cv3.lm import DIM, HEAD_DIM, HEADS, KV_HEADS, LAYERS, SOS, TASK  # noqa: E402


def load(path):
    return torch.load(path, map_location="cpu", weights_only=True, mmap=True)


def rms(x):
    return x * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + 1e-6)


class Teacher:
    def __init__(self, model: str, dtype: torch.dtype = torch.float32):
        sd = load(f"{model}/llm.pt")

        def get(k):
            return sd[k].cuda().to(dtype)

        self.text, self.speech = get("llm.model.model.embed_tokens.weight"), get("speech_embedding.weight")
        self.head = sd["llm_decoder.weight"].cuda().float() * sd["llm.model.model.norm.weight"].cuda().float()
        self.layers = []
        for i in range(LAYERS):
            p = f"llm.model.model.layers.{i}."
            self.layers.append({k.removeprefix(p): get(k) for k in sd if k.startswith(p)})
        angle = torch.arange(4096).float()[:, None] / (1e6 ** (torch.arange(0, HEAD_DIM, 2).float() / HEAD_DIM))[None]
        self.cos, self.sin = angle.cos().repeat(1, 2).cuda(), angle.sin().repeat(1, 2).cuda()

    def embed(self, text, speech) -> torch.Tensor:
        """[sos] text [task] speech"""
        text, speech = (torch.from_numpy(np.asarray(ids, np.int64)).cuda() for ids in (text, speech))
        return torch.cat([self.speech[SOS][None], self.text[text], self.speech[TASK][None], self.speech[speech]])

    @torch.inference_mode()
    def states(
        self,
        x: torch.Tensor,
        at: torch.Tensor,
        layers: tuple[int, ...] = (LAYERS,),
        see=lambda name, layer, inputs: None,
        cache: list | None = None,
    ) -> torch.Tensor:
        """x [B, T, D], right padded -> normalised residual behind `layers` at the flat positions `at`: [n, layers, D].

        `see` is shown the inputs of each matrix of `cv3.lm.matrices`, before the weight of the norm.  `cache` is a
        list, empty at first, that keeps what the next position of the same sequences needs."""
        B, T, _ = x.shape
        half, before = HEAD_DIM // 2, cache[0][0].shape[2] if cache else 0
        assert not before or T == 1
        cos, sin = self.cos[before : before + T], self.sin[before : before + T]

        def turn(v):
            return (v.float() * cos + torch.cat([-v[..., half:], v[..., :half]], -1).float() * sin).to(x.dtype)

        def split(v, heads):
            return v.view(B, T, heads, HEAD_DIM).transpose(1, 2)

        out = []
        for i, w in enumerate(self.layers):
            y = rms(x.float()).to(x.dtype)
            see("qkv", i, y)
            y = y * w["input_layernorm.weight"]
            q, k, v = (
                split(F.linear(y, w[f"self_attn.{c}_proj.weight"], w[f"self_attn.{c}_proj.bias"]), h)
                for c, h in zip("qkv", (HEADS, KV_HEADS, KV_HEADS))
            )
            k = turn(k)
            if before:
                k, v = (torch.cat(pair, 2) for pair in zip(cache[i], (k, v)))
            if cache is not None:
                cache[i : i + 1] = [(k, v)]
            k, v = (z.repeat_interleave(HEADS // KV_HEADS, 1) for z in (k, v))
            y = F.scaled_dot_product_attention(turn(q), k, v, is_causal=not before)
            y = y.transpose(1, 2).reshape(B, T, DIM)
            see("out", i, y)
            x = x + F.linear(y, w["self_attn.o_proj.weight"])
            y = rms(x.float()).to(x.dtype)
            see("gate_up", i, y)
            y = y * w["post_attention_layernorm.weight"]
            y = F.silu(F.linear(y, w["mlp.gate_proj.weight"])) * F.linear(y, w["mlp.up_proj.weight"])
            see("down", i, y)
            x = x + F.linear(y, w["mlp.down_proj.weight"])
            if i + 1 in layers:
                out.append(rms(x.reshape(B * T, DIM)[at].float()))
        see("head", 0, out[-1])
        return torch.stack(out, 1)

    @torch.inference_mode()
    def logits(self, x: torch.Tensor, at: torch.Tensor, cache: list | None = None) -> torch.Tensor:
        """[n, 6761]"""
        return F.linear(self.states(x, at, cache=cache)[:, -1], self.head)
