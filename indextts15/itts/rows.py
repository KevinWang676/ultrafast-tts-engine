"""The language model for many rows at once (kernels/lm_rows.cu): prompts, and latent vectors of finished sentences"""

from __future__ import annotations

import ctypes as C

import numpy as np
import torch

from . import cuda
from .cuda import SMS
from .lm import _POINTERS, CHUNK, DT, HEADS, LAYERS, ROW, WARPS, Ctx, D, pack

CREW = 11  # as in lm_rows.cu


class _Grid(C.Structure):
    _fields_ = [("rows", C.c_int), ("outs", C.c_int)]


class _Batch(C.Structure):
    _fields_ = [(n, C.c_int) for n in ("number", "tiles", "layers", "decoder")] + [
        (n, _Grid) for n in ("s1", "s3", "s4", "s5")
    ]


class _Extra(C.Structure):
    _fields_ = [
        (n, C.c_void_p)
        for n in ("x", "ln2", "c1", "c4", "c35", "text", "tpos", "w1", "b1", "w2", "b2", "latent", "full")
    ]


def grid(outs: int, columns: int, tiles: int, parts: int = 1) -> tuple[int, int]:
    """Into how many groups to divide the tiles of 8 rows and those of 16 outputs, so that the busiest SM is done early.
    It has to compute its rectangle and to read the inputs and weights for it at about 50 KB per microsecond."""

    def cost(gr, go):
        r, o = -(-tiles // gr), -(-outs // go)
        compute = -(-o * -(-r // 4) // 4) * 4 * columns * 4 * 16 / 2700
        read = (r * columns + o * columns * CHUNK[10] / 1024 + (o * r if parts > 1 else 0)) / 50
        return max(compute, read) + 0.3 * min(compute, read)

    most = SMS // parts
    return min(
        ((gr, go) for gr in range(1, min(tiles, most) + 1) for go in range(1, min(outs, most // gr) + 1)),
        key=lambda g: (cost(*g), g),
    )


class Rows:
    def __init__(
        self,
        sd: dict[str, torch.Tensor],
        kv: torch.Tensor,
        ks: torch.Tensor,
        slots: int,
        PT: int,
        tiles: int = 48,
        vectors: int | None = None,
        latents: int | None = None,
        **defines,
    ):
        """sd: weights of the checkpoint.  kv, ks: the cache of the decoder, `slots` sequences of `PT` tiles of 16
        positions; this class has one of its own, in fp16.  tiles: of 8 rows each, in a launch.  vectors: how many
        finished embeddings there is room for in buf["upload"]; latents: rows of buf["latent"]"""
        self.tiles, self.PT = tiles, PT
        self.mod = cuda.Module("lm_rows.cu", {"WBITS": 10, "COPIES": 1, **defines}, registers=168)
        z = lambda *s, t=torch.float32: torch.zeros(*s, dtype=t, device="cuda")  # noqa: E731
        g = lambda n: sd[n].to("cuda", torch.float32)  # noqa: E731
        i32, T = torch.int32, tiles
        b = self.buf = dict(kv=kv, ks=ks, emb=g("mel_embedding.weight"), pos=g("mel_pos_embedding.emb.weight"))
        b.update(
            u=z(DT, T, 32, 2, t=i32),
            pn=z(DT, T * 8, 2),
            q=z(DT, T, 32, 2, t=i32),
            o=z(DT, T, 32, 2, t=i32),
            h=z(4 * DT, T, 32, 2, t=i32),
        )
        b.update(
            part=z(8, DT, T, 32, 4),
            row=z(T * 8, 8, t=i32),
            upload=z(vectors or T * 8, D),
            latent=z(latents or T * 8, D),
            xr=z(T * 8, D),
            counter=z(128, t=i32),
        )
        e = self.extra = dict(x=z(DT, T, 32, 4), c1=z(LAYERS, 3 * D, 2), c4=z(LAYERS, 4 * D, 2), c35=z(LAYERS, D, 2))
        b["ln1"], e["ln2"] = (torch.stack([g(f"gpt.h.{i}.ln_{k}.weight") for i in range(LAYERS)]) for k in (1, 2))
        names = ("attn.c_attn", "attn.c_proj", "mlp.c_fc", "mlp.c_proj")
        b["w"] = z(LAYERS, 640 * 20 + 80 * 80, CHUNK[10], t=torch.uint8)
        for i in range(LAYERS):
            p, at, real = f"gpt.h.{i}.", 0, {}
            for n in names:
                chunks, real[n] = pack(g(p + n + ".weight").T, 10)
                chunks = chunks.flatten(0, 1)
                b["w"][i, at : at + len(chunks)] = chunks
                at += len(chunks)
            w1, b1, w2, b2 = (g(p + n) for n in ("ln_1.weight", "ln_1.bias", "ln_2.weight", "ln_2.bias"))
            e["c1"][i] = torch.stack([real[names[0]] @ w1, real[names[0]] @ b1 + g(p + "attn.c_attn.bias")], -1)
            e["c4"][i] = torch.stack([real[names[2]] @ w2, real[names[2]] @ b2 + g(p + "mlp.c_fc.bias")], -1)
            e["c35"][i] = torch.stack([g(p + "attn.c_proj.bias"), g(p + "mlp.c_proj.bias")], -1)
        e["w1"], e["b1"] = g("gpt.ln_f.weight"), g("gpt.ln_f.bias")
        e["w2"], e["b2"] = g("final_norm.weight"), g("final_norm.bias")
        e["text"], e["tpos"], e["latent"] = g("text_embedding.weight"), g("text_pos_embedding.emb.weight"), b["latent"]
        e["full"] = z(LAYERS, slots, HEADS, PT, 8, 32, 4, t=i32)
        self.h_error, p_error = cuda.mapped((1,), i32)  # see LM
        address = {n: t.data_ptr() for n, t in b.items()} | {"error": p_error}
        ctx = Ctx(*(address.get(n, 0) for n in _POINTERS), 0, slots, PT)
        self.mod.set_global("cx", ctx)
        self.mod.set_global("ex", _Extra(*(e[n].data_ptr() for n, _ in _Extra._fields_)))
        self.launches, self._grids = 0, {}
        cuda.drain()

    def run(
        self, stream: torch.cuda.Stream, rows: np.ndarray, positions: int, decoder: bool = False, layers: int = LAYERS
    ) -> None:
        """rows [n] (lm.ROW): what is computed; a tile of 8 rows belongs to one sequence.  tok: a speech token, V + a
        token of the text, or -1 - i for the vector buf["upload"][i].  positions: the most that a row sees.  decoder:
        the decoder shall see these positions, too.  Leaves the residual behind the last layer in buf["xr"]."""
        n = -(-len(rows) // 8)
        if n > self.tiles:
            raise ValueError(f"{len(rows)} rows, at most {self.tiles * 8}")
        if n not in self._grids:
            self._grids[n] = [_Grid(*grid(*s)) for s in ((240, 20, n), (80, 20, n), (320, 20, n), (80, 10, n, 8))]
        every = np.zeros(n * 8, ROW)
        every["slot"] = -1
        every[: len(rows)] = rows
        shared = 16 + n * 8 * (8 + 32) + 16 * WARPS * (4 * 32 + 2 + 16) + (-(-positions // 16) + 4) * 512
        with torch.cuda.stream(stream):
            cuda.upload(every.view(np.int32).reshape(-1, 8), self.buf["row"][: n * 8])
            self.mod["lm_rows"](
                stream,
                SMS,
                (CREW + 1) * 32,
                _Batch(self.launches, n, layers, int(decoder), *self._grids[n]),
                shared=shared,
            )
        self.launches += 1

    def latents(self, stream: torch.cuda.Stream, first: int, count: int, to: int) -> None:
        """The two norms behind the last layer, for `count` rows of the last run: buf["latent"][to ...]"""
        self.mod["lm_norms"](stream, count, 256, first, to, shared=64)
