"""The speech language model on the GPU: weights in the order in which the kernel reads them, and the launches."""

from __future__ import annotations

import ctypes as C
from typing import NamedTuple

import numpy as np
import torch

from . import cuda, draft
from .cuda import SMS

D, HEADS, LAYERS, V, VT, VS, DT = 1280, 20, 24, 8194, 513, 512, 80
WARPS, SHARED = 10, 101376
START_TEXT, STOP_TEXT, START, STOP = 0, 1, 8192, 8193
ROW = np.dtype(
    [(n, np.int32) for n in ("slot", "tok", "pos", "at", "limit")] + [("now", np.uint32), ("_", np.int32, 2)]
)
CHUNK, THIN = {10: 1312, 8: 1056}, 544  # bytes of 16 x 64 weights by their bits, and of those of the draft network
LAYER_K, LAYER_CHUNKS = 1, 151  # chunks of an SM with the constants of a layer, and with its weights as well

SEQ = np.dtype(
    [(n, np.int32) for n in ("slot", "state", "n", "most")]
    + [("seed", np.uint32, 2), ("len", np.int32), ("last", np.uint32)]
    + [(n, np.int32) for n in ("_0", "first", "tok", "from", "_1")]
    + [("inv", np.float32, 3)]
)
PLACES, TAPS, SEEN, OUT = 16, 3, 260, 820  # as in lm_base.h
FUSE_SMS = 40
AT_FC, AT_PR, AT_HD = 40, 100, 150  # chunks of an SM in front of W1, W2, W3, as in lm_draft.h
DRAFT_CHUNKS = AT_HD + 80
NODES, KEYS = 192, 8
TREE = 5 * NODES * 4 + 4 * PLACES * 4  # bytes of struct Tree
WINDOW = 8192  # bytes that a pump of lm_stream.h fetches at a time

_POINTERS = (
    "w ln1 emb pos upload row u pn pf q o h part kv ks fresh fresh_s logits xr counter error seq seen out h_out "
    "h_state win dw db demb dpos tap top cand ends"
).split()


class Ctx(C.Structure):
    _fields_ = [(n, C.c_void_p) for n in _POINTERS] + [
        ("dw_units", C.c_int),
        ("slots", C.c_int),
        ("PT", C.c_int),
        ("tap_layer", C.c_int * TAPS),
        ("means", C.c_float * 5),
        ("tau", C.c_float),
        ("reach", C.c_float),
        ("ends_k", C.c_float * 8),
        ("trust", C.c_float * 3),
        ("nothing", C.c_uint32),  # stays 0
    ]


class Start(C.Structure):
    _fields_ = [(n, C.c_int) for n in "slot len most first punished".split()] + [("seed", C.c_uint32 * 2)]


class Launch(C.Structure):
    _fields_ = [
        (n, C.c_int) for n in "number first last head passes S R C depth attending area area_ ring ring_ before".split()
    ]


class Origin(C.Structure):
    _fields_ = [("from_", C.c_byte * PLACES), ("start", Start * PLACES)]


def _order():
    """(row, column) of the element in [lane][word][half] of a 16 x 16 tile as the tensor cores want it"""
    lane, word, half = np.meshgrid(np.arange(32), np.arange(4), np.arange(2), indexing="ij")
    return lane // 4 + 8 * (word & 1), (lane % 4) * 2 + 8 * (word >> 1) + half


def quantize(m: torch.Tensor, bits: int) -> tuple[torch.Tensor, torch.Tensor]:
    """m [..., 64] -> integer codes, scales [...] (exact in fp16).  10 bits: a small float (sign, 2 exponent, 7 fraction
    bits)"""
    top = m.abs().amax(-1).clamp_min(1e-9)
    if bits == 10:
        s = torch.exp2(torch.floor(torch.log2(top)) + 1).clamp_min(2.0**-24)  # magnitudes in [0, s)
        a = (m.abs() / s[..., None]).clamp_max(1 - 2.0**-8)
        e = torch.floor(torch.log2(a.clamp_min(2.0**-20))).clamp(-3, -1)
        q = (a * torch.exp2(7 - e)).round()  # units of the octave: 128 .. 255 above the last one, 0 .. 255 in it
        q = q + (e + 3) * 128  # exponent and fraction are consecutive: a carry moves to the next octave by itself
        return (q.clamp_max(1023 - 512 + 0.0) + 512 * (m < 0)).to(torch.int32), s * 2.0**11
    s = (top / 127).half().float()
    return (m / s[..., None]).round().clamp(-127, 127).to(torch.int32) + 128, s


def dequantize(code: torch.Tensor, scale: torch.Tensor, bits: int) -> torch.Tensor:
    if bits == 10:
        e, f = (code >> 7) & 3, (code & 127).float()
        v = torch.where(e > 0, (128 + f) * torch.exp2(e.float() - 1), f) * 2.0**-7 * 2.0**-14
        return torch.where(code >= 512, -v, v) * scale[..., None]
    return (code - 128).float() * scale[..., None]


def _bytes(scale: torch.Tensor) -> torch.Tensor:
    """fp16 numbers [..., 16] -> bytes [..., 32]: 8 pairs of the rows r and r + 8"""
    s = scale.half().view(torch.int16).to(torch.int32) & 0xFFFF
    s = torch.stack([s[..., :8], s[..., 8:]], -1)
    return torch.stack([s & 255, s >> 8], -1).to(torch.uint8).flatten(-3)


def pack(
    m: torch.Tensor, bits: int, coded: tuple[torch.Tensor, torch.Tensor] | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """m [out, in] -> bytes [out / 16][in / 64][CHUNK], and the matrix that these stand for.
    coded: (codes [out, in], scales [out, in / 64]) with 8 bits, if they are known already (rounding.py)"""
    outs, chunks = len(m), m.shape[1] // 64
    R = -(-outs // 16)

    def fill(x):
        return torch.nn.functional.pad(x, (0, 0, 0, R * 16 - outs))

    if coded is None:
        code, scale = quantize(fill(m.float()).view(R, 16, chunks, 64).transpose(1, 2), bits)  # [R, chunk, 16, 64]
    else:
        code, scale = (fill(x.to(m.device)) for x in coded)
        code = code.to(torch.int32).view(R, 16, chunks, 64).transpose(1, 2)
        scale = scale.float().view(R, 16, chunks).transpose(1, 2)
        code = torch.where(code == 0, 128, code)  # no code is 0: these are the outputs that fill up the last tile
    real = dequantize(code, scale, bits).transpose(1, 2).reshape(R * 16, -1)[:outs]
    r, c = (torch.from_numpy(z.reshape(-1)).to(m.device) for z in _order())
    t = code.view(R, chunks, 16, 4, 16).transpose(2, 3)[:, :, :, r, c].view(R, chunks, 4, 32, 4, 2)
    # t: [R, chunk, tile, lane, word, half].
    # bytes of a tile and lane: x = (w0 h0, w1 h0, w0 h1, w1 h1), y = the same with w2, w3
    byte = ((0, 0), (1, 0), (0, 1), (1, 1), (2, 0), (3, 0), (2, 1), (3, 1))
    high = (t >> (bits - 8)).to(torch.uint8)
    b = torch.stack([high[..., w, h] for w, h in byte], -1)  # [R, chunk, tile, lane, 8]
    planes = [b[:, :, k : k + 2].transpose(2, 3).reshape(R, chunks, 512) for k in (0, 2)]
    if bits == 10:
        # the last two bits of all codes, [R, chunk, tile, lane], 16 bits
        w = sum((t[..., w, h] & 3) << (2 * w + 8 * h) for w in range(4) for h in range(2))
        planes.append(torch.stack([w & 255, w >> 8], -1).to(torch.uint8).transpose(2, 3).reshape(R, chunks, 256))
    out = torch.cat([*planes, _bytes(scale)], -1)
    assert out.shape[-1] == CHUNK[bits]
    return out, real


def pack_thin(codes: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """The same with 4 bits, for the draft network (draft.py): bytes [out / 16][in / 64][THIN]"""
    R, chunks = codes.shape[0] // 16, codes.shape[1] // 64
    q = codes.view(R, 16, chunks, 64).transpose(1, 2).to(torch.int64)  # [R, chunk, 16, 64]
    scale = scales.view(R, 16, chunks).transpose(1, 2)
    r, c = (torch.from_numpy(z.reshape(-1)).to(codes.device) for z in _order())
    t = q.view(R, chunks, 16, 4, 16).transpose(2, 3)[:, :, :, r, c].view(R, chunks, 4, 32, 4, 2)
    # t: [R, chunk, tile, lane, word, half].  u: [R, chunk, lane, tile], 32 bits
    u = sum(t[..., w, h] << (4 * w + 16 * h) for w in range(4) for h in range(2)).transpose(2, 3)
    words = torch.stack([u >> 8 * k & 255 for k in range(4)], -1).to(torch.uint8).reshape(R, chunks, 512)
    return torch.cat([words, _bytes(scale)], -1)


def _columns(n: int) -> list[int]:
    """order in which the n columns of a matrix are stored: the first ones of all warps, then the second ones
    (lm_layers.h, products)"""
    return [w * (n // WARPS) + k for k in range(n // WARPS) for w in range(WARPS)]


class Weights(NamedTuple):
    """What the kernel reads, on the GPU"""

    w: torch.Tensor  # bytes [chunks][SMS][CHUNK]: the layers, then the head
    ln1: torch.Tensor  # [LAYERS, D] weights of the first norm of every layer
    ends: torch.Tensor  # [2, D] rows of the head for START and STOP, times the weights of the two norms in front of it
    ends_k: list[float]  # the constants for these two, as those of the other tokens in the first chunk of the head
    means: list[float]  # of w, b, w^2, 2 w b, b^2 of the first one of the two norms
    embedding: torch.Tensor
    positions: torch.Tensor


def arrange(
    sd: dict[str, torch.Tensor],
    codes: dict[str, tuple[torch.Tensor, torch.Tensor]] | None = None,
    real: dict | None = None,
) -> Weights:
    """The checkpoint in the order in which the SMs read it.  codes: of the matrices, see `pack`.  `real` gets the
    matrices that the kernel computes with"""
    g, codes, real = (lambda n: sd[n].to("cuda", torch.float32)), codes or {}, {} if real is None else real
    sm = np.arange(SMS)
    # row tiles of an SM as in lm.cu: tile_s1, tile_s4
    rows1 = [[s] if 64 <= s < 80 else [s, 128 + s if s < 64 else 112 + s] for s in sm]
    rows4 = [[s, 128 + s] if s < 64 else [s, 128 + s, 192 + s] for s in sm]
    stages = {
        "attn.c_attn": (rows1, [_columns(20)] * SMS),
        "attn.c_proj": ([[s] if s < DT else [] for s in sm], [_columns(20)] * SMS),
        "mlp.c_fc": (rows4, [_columns(20)] * SMS),
        "mlp.c_proj": (
            [[s // 8 * 5 + i for i in range(5)] for s in sm],
            [[s % 8 * 10 + c for c in _columns(10)] for s in sm],
        ),
    }

    def listed(rows, columns):
        # an SM has the chunks of its first row tiles (3 of 5, 2 of 4) in front of those of the others
        few = len(rows) if len(rows) <= 3 else (len(rows) + 1) // 2
        return [(c, r) for part in (rows[:few], rows[few:]) for c in columns for r in part]

    # For every matrix: number of the chunk (behind the one with the constants), SM, row tile, column
    plan, at = {}, [LAYER_K] * SMS
    for name, (rows, columns) in stages.items():
        p = [(at[s] + k, s, r, c) for s in sm for k, (c, r) in enumerate(listed(rows[s], columns[s]))]
        for s in sm:
            at[s] += len(rows[s]) * len(columns[s])
        plan[name] = torch.tensor(np.array(p, np.int64)).cuda().T
    assert at == [LAYER_CHUNKS] * SMS
    head = LAYERS * LAYER_CHUNKS
    w = torch.zeros(head + LAYER_K + 80, SMS, CHUNK[8], dtype=torch.uint8, device="cuda")
    wf, bf, wn, bn = g("gpt.ln_f.weight"), g("gpt.ln_f.bias"), g("final_norm.weight"), g("final_norm.bias")
    ln1 = torch.stack([g(f"gpt.h.{i}.ln_1.weight") for i in range(LAYERS)])
    for i in range(LAYERS):
        p, mine = f"gpt.h.{i}.", {}
        w1, b1, w2, b2 = g(p + "ln_1.weight"), g(p + "ln_1.bias"), g(p + "ln_2.weight"), g(p + "ln_2.bias")
        for name, (n, s, r, c) in plan.items():
            full = p + name + ".weight"
            chunks, mine[name] = pack(g(full).T, 8, codes.get(full))
            w[i * LAYER_CHUNKS + n, s] = chunks[r, c]
            real[full] = mine[name].T.cpu()
        c1 = torch.stack([mine["attn.c_attn"] @ w1, mine["attn.c_attn"] @ b1 + g(p + "attn.c_attn.bias")], -1).view(
            -1, 16, 2
        )
        c4 = torch.stack([mine["mlp.c_fc"] @ w2, mine["mlp.c_fc"] @ b2 + g(p + "mlp.c_fc.bias")], -1).view(-1, 16, 2)
        c35 = torch.stack([g(p + "attn.c_proj.bias"), g(p + "mlp.c_proj.bias")], -1).view(-1, 16, 2)
        nxt = ln1[i + 1] if i + 1 < LAYERS else wf * wn
        f = torch.stack([wf, bf], -1).view(-1, 16, 2)
        k = torch.zeros(SMS, 256, device="cuda")  # struct Constants
        for s in sm:
            k[s, : 32 * len(rows1[s])] = c1[rows1[s]].flatten()
            k[s, 64 : 64 + 32 * len(rows4[s])] = c4[rows4[s]].flatten()
            if s < DT:
                k[s, 160:] = torch.cat(
                    [c35[s].flatten(), w2[s * 16 : s * 16 + 16], nxt[s * 16 : s * 16 + 16], f[s].flatten()]
                )
        w[i * LAYER_CHUNKS, :, :1024] = k.view(torch.uint8)
    m, r = pack(g("mel_head.weight"), 8, codes.get("mel_head.weight"))
    r[VS * 16 :] = g("mel_head.weight")[VS * 16 :]  # the last two tokens are computed with the exact weights
    real["mel_head.weight"] = r.cpu()
    ch = torch.stack([r @ (wf * wn), r @ (bf * wn), r @ wn, r @ bn], -1)
    k = torch.zeros(SMS, 4 * 64, device="cuda")
    for s in sm:
        rows = list(range(s, VS, SMS))
        k[s] = ch[: VS * 16].view(VS, 64)[rows].flatten()
        c, n = zip(*listed(rows, _columns(20)))
        w[head + LAYER_K :, s] = m[list(n), list(c)]
    w[head, :, :1024] = k.view(torch.uint8)
    means = [x.mean().item() for x in (wf, bf, wf * wf, 2 * wf * bf, bf * bf)]
    return Weights(
        w,
        ln1,
        r[VS * 16 :] * (wf * wn),
        ch[VS * 16 :].flatten().tolist(),
        means,
        g("mel_embedding.weight"),
        g("mel_pos_embedding.emb.weight"),
    )


class LM:
    def __init__(
        self,
        weights: Weights,
        net: dict | None = None,
        *,
        tiles: int = 4,
        slots: int = 4,
        positions: int = 1024,
        **defines,
    ):
        """net: the draft network (draft.py).  tiles: 8 rows each, at most 4.  slots: sequences that are remembered,
        with `positions` each"""
        self.tiles, self.slots, self.chunk = tiles, slots, CHUNK[8]
        self.warps, self.batch = WARPS + 2, defines.get("BATCH", 3)
        registers = 16384 // (-(-self.warps // 4) * 32) // 8 * 8  # a quarter of the SM has 16384 and every fourth warp
        self.mod = cuda.Module("lm.cu", {"WBITS": 8, **defines}, carveout=100, registers=registers)
        i32, u8 = torch.int32, torch.uint8

        def z(*shape, t=torch.float32):
            return torch.zeros(*shape, dtype=t, device="cuda")

        b = self.buf = {}
        self.PT = positions // 16 + 2
        T, R = tiles, tiles * 8
        # The weights of the draft network stand right behind those of the language model.  The kernel fetches them in
        # windows, and the last one has to be a whole one, too
        ours = weights.w.nbytes
        end = ours + (DRAFT_CHUNKS if net else 0) * SMS * THIN
        self.weights = torch.cat([weights.w.flatten(), z(-(-end // WINDOW) * WINDOW - ours, t=u8)])
        b["w"], b["ln1"], b["ends"] = self.weights[:ours], weights.ln1, weights.ends
        if net:
            b["dw"] = self.weights[ours:end].view(DRAFT_CHUNKS, SMS, THIN)
        b["emb"], b["pos"] = weights.embedding, weights.positions
        self.means, self.ends_k = weights.means, weights.ends_k
        b["upload"], b["row"] = z(R, D), z(R, 8, t=i32)
        copies = 4  # COPIES in lm.cu, at most
        T2 = max(T, 2)  # the draft network has up to 16 columns
        b["u"], b["q"], b["o"], b["h"] = (z(n, T2, 32, 2, t=i32) for n in (copies * DT, DT, copies * DT, 4 * DT))
        b["pn"], b["pf"], b["part"] = z(copies * DT, T2 * 8, 2), z(DT, R, 2, 4), z(8, DT, T2, 32, 4)
        b["kv"], b["ks"] = (z(LAYERS, slots, HEADS, self.PT, n, t=u8) for n in (2048, 128))  # KV_TILE, KS_TILE
        b["fresh"], b["fresh_s"] = (z(HEADS, (T + 1) // 2, n, t=u8) for n in (2048, 128))
        b["logits"], b["xr"], b["counter"] = z(R, 16 * VT), z(R, D), z(128, t=i32)
        b["seq"], b["win"] = z(PLACES, SEQ.itemsize // 4, t=i32), z(R, t=i32)
        b["seen"], b["out"] = z(slots, SEEN, t=i32), z(slots, OUT, t=i32)
        b["seq"][:, 0] = b["row"][:, 0] = -1
        self.h_out, p_out = cuda.mapped((slots, OUT), i32)
        self.h_state, p_state = cuda.mapped((slots,), i32)
        self.h_error, p_error = cuda.mapped((1,), i32)  # not 0: a barrier was not reached, nothing can be trusted
        b["tap"], b["top"], b["cand"] = z(TAPS, DT, T, 32, 2, t=i32), z(R, SMS, KEYS, t=i32), z(16, SMS, 2, 2)
        self._load_draft(net)
        host = {"h_out": p_out, "h_state": p_state, "error": p_error}
        self.ctx = Ctx(
            *(C.c_void_p(host[n] if n in host else b[n].data_ptr()) for n in _POINTERS),
            b["dw"].nbytes >> 10 if net else 0,
            slots,
            self.PT,
            (C.c_int * TAPS)(*self.tap_layers),
            (C.c_float * 5)(*self.means),
            self.tau,
            self.reach,
            (C.c_float * 8)(*self.ends_k),
            (C.c_float * 3)(*self.trust),
        )
        self.mod.set_global("cx", self.ctx)
        self.launches = 0
        cuda.drain()

    def _load_draft(self, net: dict | None) -> None:
        """The draft network for lm_draft.h"""
        b, dev = self.buf, "cuda"
        self.tap_layers, self.tau, self.reach, self.trust = (0,) * TAPS, 1.0, 1.0, (0.0,) * 3
        if net is None:
            b.update(
                dw=torch.zeros(1, device=dev),
                db=torch.zeros(SMS, 4, 16, device=dev),
                demb=torch.zeros(1, device=dev),
                dpos=torch.zeros(1, device=dev),
            )
            return
        g = lambda n: net[n].to(dev, torch.float32)  # noqa: E731
        self.tap_layers, self.tau, self.reach, self.trust = net["layers"], 1.0 / net["tau"], net["reach"], net["trust"]
        b["demb"], b["dpos"] = g("embedding"), g("positions")
        w = b["dw"]
        c0, c1, c2, c3 = (pack_thin(*draft.matrix(net, n)) for n in ("fuse", "fc", "pr", "head"))
        fuse = [c0[:, k * 20 : k * 20 + 20] for k in range(TAPS)]
        b1, b2 = g("fc_bias").view(-1, 16), g("pr_bias").view(-1, 16)
        b["db"] = torch.zeros(SMS, 4, 16, device=dev)
        c20, c10 = _columns(20), _columns(10)
        for s in range(SMS):
            if s < TAPS * FUSE_SMS:
                rows = [s % FUSE_SMS * 2, s % FUSE_SMS * 2 + 1]
                w[:AT_FC, s] = fuse[s // FUSE_SMS][rows][:, c20].transpose(0, 1).reshape(-1, THIN)
            rows = [s, 128 + s] if s < 64 else [s, 128 + s, 192 + s]
            w[AT_FC : AT_FC + 20 * len(rows), s] = c1[rows][:, c20].transpose(0, 1).reshape(-1, THIN)
            b["db"][s, : len(rows)] = b1[rows]
            if s < DT:
                b["db"][s, 3] = b2[s]
            part = c2[s // 8 * 5 : s // 8 * 5 + 5][:, [s % 8 * 10 + c for c in c10]]
            w[AT_PR:AT_HD, s] = part.transpose(0, 1).reshape(-1, THIN)
            w[AT_HD:, s] = c3[list(range(s, VS, SMS))][:, c20].transpose(0, 1).reshape(-1, THIN)

    def launch(
        self,
        stream,
        rows: int,
        first: int = 0,
        last: int = LAYERS,
        head: bool = True,
        positions: int = 0,
        passes: int = 1,
        S: int = 0,
        C_: int = 8,
        depth: int = 8,
        before: int = 0,
        places=None,
        R: int = 8,
    ) -> None:
        """One launch of the kernel.  S = 0: the rows in buf["row"], once; R in a row belong to one sequence.  S > 0:
        decodes sequences, with rows / S rows each.  positions: the most that a row sees in the cache.  places [S]:
        where the sequences come from: their place in the launch before, which had `before` rows for each, a Start for a
        new one, or None.  Without it they are in buf["seq"] and buf["row"]"""
        tiles = next(t for t in (1, 2, 4) if t * 8 >= rows)
        # View in lm_base.h:
        fixed = 64 + tiles * 512 + 1024 + tiles * 256 + (1 + WARPS) * max(tiles, 2) * 64 + 16
        fixed += PLACES * 8 + PLACES * SEQ.itemsize + 16 * 24 + 34 * 8 + 1024 + 256 + 128 + TAPS * 128 + 128
        # The attention works on parts of a tile of 8 rows
        if S and rows // S not in (1, 2, 4, 8, 16, 32) or rows > self.tiles * 8:
            raise ValueError(f"{rows} rows for {S} sequences")
        columns = 1 if S * C_ <= 8 or rows == S else 2
        assert not S or rows == S or (S * ((1 + C_ * depth + 3) & ~3) <= NODES and S * C_ <= 16)
        assert depth <= 8  # (`attend`)
        # Partial sums;  those of the head, keys, hit in lm.cu;  sums (and score), gum, tree in lm_draft.h
        sums = 5 * (3 if tiles > 2 else 5) * 512 * tiles
        heads = (5 * (2 if tiles > 2 else 4) * 512 + 80 * 8 * 4) * tiles + 5 * 128
        between = 5 * 5 * 512 * columns + PLACES * 64 * 4 + TREE
        parts = max(sums, heads, between if S else 0)
        cached = -(-(positions or (self.PT - 2) * 16) // 16) + 2
        attention = WARPS // 2 * 4 * 512 + WARPS * (4 * 8 + 64 * 4 + 4 * 8) + 8 * 512 + 4 * 512 + cached * 512
        R = rows // S if S else R
        jobs = HEADS * (tiles * 8 // R if R < 8 else tiles)
        area = [(fixed + x + 15) // 16 * 16 for x in (max(parts, attention), parts)]
        ring = [(SHARED - x) // (self.chunk + 8) // self.batch * self.batch for x in area]
        self.last_ring = ring
        a = Launch(
            self.launches, first, last, int(head), passes, S, R, C_, depth, min(jobs, SMS), *area, *ring, before or R
        )
        p, new = Origin(), 0
        for s in range(S):
            x = s if places is None else places[s]
            if isinstance(x, Start):
                p.start[new], x = x, PLACES + new
                new += 1
            p.from_[s] = -1 if x is None else x
        self.mod[f"lm_pass_{tiles}"](
            stream, SMS, self.warps * 32, a, p, shared=max(x + n * (self.chunk + 8) for x, n in zip(area, ring))
        )
        self.launches += 1
