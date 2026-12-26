"""Speech language model runtime: weight packing, KV cache, CUDA graphs and row primitives.

See kernels/lm.cu for the execution model.  Everything a running sequence needs lives in a GPU-side `Row`; sampling,
stop detection and feeding the sampled token back happen on the GPU, so one graph launch makes several passes over the
model without a host round trip.  With a draft network, a pass over few sequences yields about two tokens for each of
them.  All methods only enqueue work on `stream`; the host learns about progress by reading `state`, `tokens` and
`passes` (host-mapped memory written by the GPU after every pass).
"""

from __future__ import annotations

import ctypes as C
import logging
import time
from collections import deque
from collections.abc import Iterator

import numpy as np
import torch
import torch.nn.functional as F

from . import cuda

log = logging.getLogger("cv3")
LAYERS, DIM, HEADS, KV_HEADS, HEAD_DIM, FFN = 24, 896, 14, 2, 64, 4864
SPEECH_VOCAB, CODES = 6761, 6561
SOS, EOS, TASK = 6561, 6562, 6563
VPAD = 6768
RUNNING, DONE_STOP, DONE_LENGTH = 0, 1, 2

ROW = np.dtype(  # struct Row in lm.cu
    [
        ("slot", "i4"),
        ("pos", "i4"),
        ("tok", "i4"),
        ("n", "i4"),
        ("min_len", "i4"),
        ("max_len", "i4"),
        ("seed", "u8"),
        ("recent", "i4", 10),
        ("from", "i4"),
        ("pad", "i4"),
    ]
)
assert ROW.itemsize == 80
GUESSES, TAPS = 7, 3  # as in lm.cu


def matrices(sd: dict[str, torch.Tensor]) -> Iterator[tuple[str, int, torch.Tensor]]:
    """(name, layer, weights) of all matrices of the language model as the kernels multiply them: q, k and v in one,
    gate and up in one, and each times the weight of the norm in front of it."""

    def get(name):
        return sd[name].float()

    for i in range(LAYERS):
        p = f"llm.model.model.layers.{i}."
        qkv = torch.cat([get(f"{p}self_attn.{c}_proj.weight") for c in "qkv"])
        yield "qkv", i, qkv * get(f"{p}input_layernorm.weight")
        yield "out", i, get(f"{p}self_attn.o_proj.weight")
        gate_up = torch.cat([get(f"{p}mlp.{c}_proj.weight") for c in ("gate", "up")])
        yield "gate_up", i, gate_up * get(f"{p}post_attention_layernorm.weight")
        yield "down", i, get(f"{p}mlp.down_proj.weight")
    head = get("llm_decoder.weight") * get("llm.model.model.norm.weight")
    yield "head", 0, F.pad(head, (0, 0, 0, VPAD - SPEECH_VOCAB))


def step_sizes(w: torch.Tensor, bits: int) -> torch.Tensor:
    """Distance between the integers for each 64 neighbours in a row of w [R, C]: the largest weight becomes the largest
    integer.  (With 10 bits it does not pay to clip it for the sake of a smaller step.)  [R, C / 64, 1], exact in fp16.
    That format has few digits for the steps of tiny weights: 555 weights of the model, all below 0.01, are clipped by
    more than one step."""
    peak = w.reshape(len(w), -1, 64).abs().amax(-1, keepdim=True)
    return (peak / ((1 << (bits - 1)) - 1)).half().float().clamp_min(2.0**-24)


def pack_matrix(
    w: torch.Tensor, bits: int, device, up: torch.Tensor | None = None
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
    """Quantises [R, C] to block-scaled integers, laid out as tensor-core operand tiles (see `unpack` in lm.cu).
    up [R, C]: which weights are rounded up, and which down; None: to the nearest integer."""
    R, K = w.shape
    assert R % 16 == 0 and K % 64 == 0, (R, K)
    w = w.to(device, torch.float32)
    top, scale = (1 << (bits - 1)) - 1, step_sizes(w, bits)
    q = w.reshape(R, K // 64, 64) / scale
    q = q.round() if up is None else q.floor() + up.reshape(q.shape)
    q = q.clamp(-top - 1, top).to(torch.int32) + (top + 1)  # unsigned
    q = q.reshape(R // 16, 16, K // 64, 4, 16).permute(0, 2, 3, 1, 4)  # [rt, G, tile, row, col]
    scale = scale.reshape(R // 16, 16, K // 64).transpose(1, 2)  # [rt, G, 16]
    lane = torch.arange(32, device=device)
    r, p = lane // 4, lane % 4  # see `mma` in kernels/common.h
    a = [q[..., r + 8 * hi, 2 * p + 8 * half + odd] for half in (0, 1) for hi in (0, 1) for odd in (0, 1)]
    a0, a1, a2, a3, a4, a5, a6, a7 = a
    order = [a0, a2, a1, a3, a4, a6, a5, a7]
    hi_plane = torch.stack([(x >> (bits - 8)).to(torch.uint8) for x in order], -1).contiguous()
    lo_plane = None
    if bits == 10:
        shifts = (0, 8, 2, 10, 4, 12, 6, 14)
        lo_plane = sum((x & 3) << s for x, s in zip(a, shifts)).to(torch.int32)
        lo_plane = torch.where(lo_plane > 32767, lo_plane - 65536, lo_plane).to(torch.int16).contiguous()
    return hi_plane, lo_plane, scale.half().contiguous()


def rounded_up(rounding: dict[str, torch.Tensor], name: str, layer: int, w: torch.Tensor) -> torch.Tensor | None:
    """Which weights of a matrix are rounded up [R, C], or None if `rounding` was not made for these weights."""
    if abs(w.abs().sum(dtype=torch.float64).item() / rounding[f"{name}_sum"][layer].item() - 1) > 1e-11:
        return None
    packed = rounding[name][layer].to(w.device)  # eight weights in a byte, the first one in the lowest bit
    return (packed[..., None] >> torch.arange(8, device=w.device) & 1).bool().reshape(w.shape)


def _tile_rows() -> tuple[torch.Tensor, torch.Tensor]:
    """Row order of the fused q|k|v matrix and the gate|up matrix expected by the kernels."""
    j = torch.arange(32).reshape(4, 8)
    rope = torch.cat([j, j + 32], 1).reshape(-1)  # tile p: dims 8p.., 8p+32..
    q = torch.cat([rope + h * 64 for h in range(HEADS)])
    k = torch.cat([rope + h * 64 for h in range(KV_HEADS)]) + HEADS * 64
    v = torch.arange(KV_HEADS * 64) + (HEADS + KV_HEADS) * 64
    n = torch.arange(FFN).reshape(-1, 8)
    return torch.cat([q, k, v]), torch.cat([n, n + FFN], 1).reshape(-1)


class _Mat(C.Structure):
    _fields_ = [("w", C.c_void_p), ("lo", C.c_void_p), ("s", C.c_void_p)]


class _Inputs(C.Structure):
    _fields_ = [("x", C.c_void_p), ("xr", C.c_void_p), ("pn", C.c_void_p), ("rr", C.c_void_p)]


class _Sequences(C.Structure):
    _fields_ = [("row", C.c_void_p), ("out", C.c_void_p), ("max_new", C.c_int), ("ev", C.c_void_p)]


class _Rows(C.Structure):
    _fields_ = [("count", C.c_int), ("index", C.c_int * 32), ("pad", C.c_int), ("row", C.c_ubyte * (32 * ROW.itemsize))]


class _Moves(C.Structure):
    _fields_ = [("count", C.c_int), ("dst", C.c_int * 64), ("src", C.c_int * 64)]


def consistently_faster(times: np.ndarray, margin: float) -> int:
    """times: [round][candidate].  Index of the first candidate, unless a later one needs less than `margin` of its time
    in all rounds but one."""
    best = 0
    for i in range(1, times.shape[1]):
        if (times[:, i] < margin * times[:, best]).sum() >= len(times) - 1:
            best = i
    return best


class SpeechLM:
    MAX_ROWS = 64
    BUCKETS = (1, 2, 4, 8)  # in units of 8 rows
    STAGES = 32  # prompt upload buffers
    # Up to so many sequences: tokens guessed for each.  Most of these fill a bucket.  They are the fastest ones for
    # real texts on an RTX 4090, see benchmarks/guesses.py; the results are the same with all of them.
    guesses = {1: 5, 2: 5, 3: 4, 4: 3, 6: 4, 8: 3, 10: 2, 16: 1, 21: 2, 32: 1}
    draft_top_p = 0.95  # does not affect results, only how often guesses are right

    def __init__(
        self,
        sd: dict[str, torch.Tensor],
        draft: dict[str, torch.Tensor] | None = None,
        rounding: dict[str, torch.Tensor] | None = None,
        *,
        slots: int = 32,
        max_tokens: int = 2816,
        max_new: int = 2048,
        bits: int = 10,
        rope_theta: float = 1e6,
        device: str = "cuda",
        stream: torch.cuda.Stream | None = None,
    ):
        """draft: weights of the draft network (taps, fuse, emb, gate, up, down, head).  It makes generation faster and
        does not change its result.  rounding: how the weights of the language model are rounded, see
        training/rounding.py; otherwise to the nearest value, which is less exact."""
        assert max_tokens % 16 == 0 and (rounding is None or bits == 10)
        self.slots, self.max_tokens, self.max_new, self.bits = slots, max_tokens, max_new, bits
        dev = self.device = torch.device(device)
        self.stream = stream or torch.cuda.Stream(dev)
        self.mod = cuda.Module("lm.cu", {"WBITS": bits}, carveout=50)
        self.text_emb = sd["llm.model.model.embed_tokens.weight"].float().contiguous()  # host side, [151936, 896]
        self.speech_emb = sd["speech_embedding.weight"].float().contiguous()

        # All weights live in one arena, in the order in which a pass reads them.
        def size(r, k):
            return self._round(r * k) + (self._round(r * k // 4) if bits == 10 else 0) + self._round(r * k // 32)

        mlp_size, head_size = size(2 * FFN, DIM) + size(DIM, FFN), size(VPAD, DIM)
        draft_size = size(DIM, TAPS * DIM) + mlp_size + head_size if draft else 0
        lm_size = LAYERS * (size(1152, DIM) + size(DIM, DIM) + mlp_size) + head_size
        self.arena = torch.zeros(draft_size + lm_size, dtype=torch.uint8, device=dev)
        self._used = 0
        if draft:

            def pad(w):
                return torch.cat([w.float(), torch.zeros(VPAD - len(w), DIM)])

            self.taps = draft["taps"].tolist()  # the draft network sees the output of these layers (1 = first)
            self.draft_emb = pad(draft["emb"]).to(dev)
            gate_up = torch.cat([draft["gate"], draft["up"]])[_tile_rows()[1]]
            self.w_draft = tuple(
                self._mat(w.float()) for w in (draft["fuse"], gate_up, draft["down"], pad(draft["head"]))
            )
        order = dict(zip(("qkv", "gate_up"), _tile_rows()))
        mats, misfits = [], 0
        for name, layer, w in matrices(sd):
            w, rows, up = w.to(dev), order.get(name, slice(None)), None
            if rounding is not None:
                up = rounded_up(rounding, name, layer, w)
                misfits += up is None
            mats.append(self._mat(w[rows], None if up is None else up[rows]))
        if misfits:
            log.warning(
                "the rounding was made for another model: %d of %d matrices are rounded to the nearest values instead",
                misfits,
                len(mats),
            )
        *mats, self.w_head = mats
        self.w = [tuple(mats[i : i + 4]) for i in range(0, len(mats), 4)]  # of each layer: qkv, out, gate_up, down
        bias = [
            torch.cat([sd[f"llm.model.model.layers.{i}.self_attn.{c}_proj.bias"].float() for c in "qkv"])[order["qkv"]]
            for i in range(LAYERS)
        ]
        pos = torch.arange(max_tokens + 1, dtype=torch.float32)[:, None]
        ang = pos * (1.0 / (rope_theta ** (torch.arange(0, HEAD_DIM, 2, dtype=torch.int64).float() / HEAD_DIM)))[None]
        B, S = self.MAX_ROWS, slots

        def z(*s, dtype=torch.float32):
            return torch.zeros(*s, dtype=dtype, device=dev)

        half, i32, u8 = torch.float16, torch.int32, torch.uint8
        self.tiles = max_tokens // 16
        self.qkv_bias, self.emb = torch.stack(bias).to(dev), self.speech_emb.to(dev)
        self.rope = torch.stack([ang.cos(), ang.sin()], -1).to(dev)
        self.kv = z(LAYERS, S, KV_HEADS, 2, self.tiles, 16 * 64, dtype=half)
        self.x, self.xr, self.pn, self.rr = z(B * DIM, dtype=half), z(B, DIM), z(56 * B), z(B, 32, 2)
        self.inputs = _Inputs(*(t.data_ptr() for t in (self.x, self.xr, self.pn, self.rr)))
        self.xq = z(B * KV_HEADS * 4 * 128, dtype=half)
        self.xo, self.xm = z(B * DIM, dtype=half), z(B * FFN, dtype=half)
        self.logits, self.out, self.events = z(B, VPAD), z(S, max_new, dtype=i32), z(8, B, 4 + GUESSES + 1, dtype=i32)
        self.picks, self._passes, self.launched = z(B, dtype=i32), z(1, dtype=torch.int64), 0
        self.drafting = bool(draft)
        if draft:
            self.features, self.guess = z(TAPS, B, DIM), z(B * GUESSES, dtype=i32)
            self.df, self.dx, self.dxr = z(B * TAPS * DIM, dtype=half), z(B * DIM, dtype=half), z(B, DIM)
            self.dpn, self.dxm, self.dlogits = z(56 * B), z(B * FFN, dtype=half), z(B, VPAD)
            self.draft_inputs = _Inputs(self.dx.data_ptr(), self.dxr.data_ptr(), self.dpn.data_ptr(), None)
        idle = np.zeros(B, ROW)
        idle["slot"] = -1
        idle = torch.from_numpy(idle.view(np.uint8).copy()).to(dev)
        # Sequences; rows of a speculative pass; sequences as the draft network sees them.
        self.row, self.pass_row, self.draft_row = idle, idle.clone(), idle.clone()
        self._stage_bytes = B * ROW.itemsize + B * DIM * 4  # prompt rows followed by their embeddings
        self.stage = z(self._stage_bytes, dtype=u8)
        self.prompt_row, self.upload = self.stage[: B * ROW.itemsize], self.stage[B * ROW.itemsize :]
        self._staging = deque(
            (torch.zeros(self._stage_bytes, dtype=u8).pin_memory(), torch.cuda.Event()) for _ in range(self.STAGES)
        )
        self._h_out, self._p_out = cuda.mapped((S, max_new), i32)
        self._h_state, self._p_state = cuda.mapped((S,), i32)
        self._h_passes, self._p_passes = cuda.mapped((1,), torch.int64)
        self.tokens, self.state = self._h_out.numpy(), self._h_state.numpy()  # [slot][n]; n | flags << 24
        self.passes = self._h_passes.numpy()  # [0]: passes completed
        self._graphs: dict[tuple, cuda.Graph] = {}
        cuda.drain()

    @staticmethod
    def _round(n: int, to: int = 256) -> int:
        return (n + to - 1) // to * to

    def _mat(self, w: torch.Tensor, up: torch.Tensor | None = None) -> _Mat:
        ptrs = []
        for part in pack_matrix(w, self.bits, self.device, up):
            if part is None:
                ptrs.append(None)
                continue
            raw = part.contiguous().view(torch.uint8).reshape(-1)
            self.arena[self._used : self._used + len(raw)] = raw
            ptrs.append(self.arena.data_ptr() + self._used)
            self._used = self._round(self._used + len(raw))
        return _Mat(*ptrs)

    # ---- kernel sequences ------------------------------------------------------------------------
    def _k(self, name: str, n: int, blocks: int, warps: int, *args, chunks: int = 0) -> None:
        self.mod[f"lm_{name}_{n}"](self.stream, blocks, warps * 32, *args, shared=chunks * n * 512)

    def _mlp(self, n: int, gu: _Mat, down: _Mat, x: _Inputs, xm: torch.Tensor, tap=cuda.NULL) -> None:
        self._k("gate", n, 608, 7, gu, x, xm, chunks=7)
        self._k("down", n, 56, 19 if n < 8 else 10, down, xm, x, tap, chunks=19)

    def _layers(self, n: int, row: torch.Tensor, cache_only: bool = False, tapped: bool = False) -> None:
        x = self.inputs
        for i, (qkv, o, gu, down) in enumerate(self.w):
            kv = self.kv[i]
            self._k("qkv", n, 72, 14, qkv, self.qkv_bias[i], x, row, self.xq, kv, self.tiles, chunks=14)
            if cache_only and i == LAYERS - 1:
                return
            self._k("attn", n, n * 8 * KV_HEADS, 16, self.xq, kv, row, self.xo, self.tiles)
            self._k("out", n, 56, 14, o, self.xo, x, chunks=14)
            tap = self.features[self.taps.index(i + 1)] if tapped and i + 1 in self.taps else cuda.NULL
            self._mlp(n, gu, down, x, self.xm, tap)
        self._k("head", n, VPAD // 16, 7, self.w_head, x, self.logits, chunks=7)

    def _guess(self, sequences: int, count: int) -> None:
        """`count` tokens for each sequence."""
        fuse, gu, down, head = self.w_draft
        n, x, row = self.bucket(sequences), self.draft_inputs, self.draft_row
        self.mod["lm_draft_first"](self.stream, sequences, 448, self.features, self.row, row, self.df, n)
        self._k("fuse", n, 56, 14, fuse, self.df, x, chunks=14)
        for j in range(count):
            self.mod["lm_draft_in"](self.stream, sequences, 256, x, row, self.draft_emb, n)
            self._mlp(n, gu, down, x, self.dxm)
            self._k("head", n, VPAD // 16, 7, head, x, self.dlogits, chunks=7)
            self.mod["lm_draft_sample"](self.stream, sequences, 512, self.dlogits, row, self.guess, j, self.draft_top_p)

    def _run(self, kind: str, sequences: int, guesses: int, steps: int) -> None:
        assert steps <= len(self.events)  # a pass must not overwrite events that the host has not been told about
        n, x, emb, rope = self.bucket(sequences * (guesses + 1)), self.inputs, self.emb, self.rope
        if not guesses:
            self._k("embed", n, n * 8, 8, x, self.row if kind == "decode" else self.prompt_row, emb, self.upload, rope)
        for step in range(steps):
            if kind != "decode":
                self._layers(n, self.prompt_row, cache_only=kind == "prefill")
                continue
            q = _Sequences(self.row.data_ptr(), self.out.data_ptr(), self.max_new, self.events[step].data_ptr())
            if guesses:
                rows = self.pass_row
                self._guess(sequences, guesses)
                self._k("expand", n, n * 8, 8, x, self.row, self.guess, sequences, guesses, rows, emb, rope)
                self._layers(n, rows, tapped=True)
                self.mod["lm_sample"](self.stream, sequences * (guesses + 1), 512, self.logits, rows, self.picks)
                self.mod["lm_judge"](self.stream, sequences, 32, q, guesses, rows, self.picks)
            else:
                self._layers(n, self.row)
                self._k("step", n, n * 8, 16, self.logits, q, self.picks, x, emb, rope)
            host = C.c_void_p(self._p_out), self.max_new, C.c_void_p(self._p_state), self._passes
            self.mod["lm_notify"](self.stream, 1, sequences, self.events[step], *host, C.c_void_p(self._p_passes))

    def graph(self, kind: str, sequences: int, guesses: int = 0, steps: int = 1) -> cuda.Graph:
        """kind: 'prefill' (cache only), 'score' (logits, no sampling) or 'decode' (`steps` passes)."""
        key = (kind, sequences, guesses, steps)
        if key not in self._graphs:
            g = cuda.Graph(self.stream)
            with g:
                self._run(kind, sequences, guesses, steps)
            self._graphs[key] = g
        return self._graphs[key]

    @classmethod
    def bucket(cls, rows: int) -> int:
        return next(b for b in cls.BUCKETS if rows <= b * 8)

    def layout(self, sequences: int) -> tuple[int, int]:
        """(sequences, guesses) of the graph that serves so many."""
        if self.drafting:
            for most, guesses in self.guesses.items():
                if sequences <= most:
                    return most, guesses
        return self.bucket(sequences) * 8, 0

    # ---- operations (all asynchronous) -----------------------------------------------------------
    def set_rows(self, updates: dict[int, np.void]) -> None:
        """Overwrite decode rows: {row index: ROW record}."""
        items = list(updates.items())
        for i in range(0, len(items), 32):
            part = items[i : i + 32]
            u = _Rows(count=len(part))
            for j, (index, rec) in enumerate(part):
                u.index[j] = index
                C.memmove(C.addressof(u.row) + j * ROW.itemsize, np.asarray(rec, ROW).tobytes(), ROW.itemsize)
            self.mod["lm_set_rows"](self.stream, 1, 32, u, self.row)

    def move_rows(self, moves: list[tuple[int, int]]) -> None:
        """[(destination, source)], disjoint; the sources become idle."""
        if moves:
            u = _Moves(count=len(moves))
            for j, (dst, src) in enumerate(moves):
                u.dst[j], u.src[j] = dst, src
            self.mod["lm_move_rows"](self.stream, 1, 64, u, self.row)

    def start(
        self, row: int, slot: int, pos: int, token: int, min_len: int, max_len: int, seed: int
    ) -> dict[int, np.void]:
        """Row update that starts decoding: `token` is the last prompt token, to be computed at position `pos`."""
        rec = np.zeros((), ROW)
        rec["slot"], rec["pos"], rec["tok"], rec["min_len"], rec["seed"], rec["from"] = (
            slot,
            pos,
            token,
            min_len,
            seed,
            -1,
        )
        rec["max_len"] = max(1, min(max_len, self.max_new, self.max_tokens - pos))
        self.state[slot] = 0
        return {row: rec}

    def _load_prompt(self, slots, positions, emb: np.ndarray) -> None:
        buf, event = self._staging[0]
        self._staging.rotate(-1)
        event.synchronize()  # done long ago unless the GPU is far behind
        host, n = buf.numpy(), len(emb)
        rows = host[: self.MAX_ROWS * ROW.itemsize].view(ROW)
        rows["slot"], rows["tok"] = -1, -1
        rows["slot"][:n], rows["pos"][:n] = slots, positions
        host[len(self.prompt_row) :].view(np.float32)[: n * DIM] = emb.reshape(-1)
        used = len(self.prompt_row) + n * DIM * 4
        with torch.cuda.stream(self.stream):
            self.stage[:used].copy_(buf[:used], non_blocking=True)
            event.record(self.stream)

    def prefill(self, prompts: list[tuple[int, np.ndarray]]) -> None:
        """Fills the cache of each (slot, embeddings [n, DIM]) from position 0; prompts share the batches."""
        slots = np.concatenate([np.full(len(e), s, np.int32) for s, e in prompts])
        pos = np.concatenate([np.arange(len(e), dtype=np.int32) for _, e in prompts])
        emb = np.concatenate([e for _, e in prompts])
        for i in range(0, len(emb), self.MAX_ROWS):
            j = min(i + self.MAX_ROWS, len(emb))
            self._load_prompt(slots[i:j], pos[i:j], emb[i:j])
            self.graph("prefill", self.bucket(j - i) * 8).launch()

    def decode(self, sequences: int, steps: int, guesses: int | None = None) -> None:
        """`steps` passes over the first `sequences` rows; `guesses` overrides the layout."""
        layout = (
            self.layout(sequences)
            if guesses is None
            else (sequences if guesses else self.bucket(sequences) * 8, guesses)
        )
        self.graph("decode", *layout, steps).launch()
        self.launched += steps

    @property
    def ahead(self) -> int:
        """Passes that have been launched and are not complete."""
        return self.launched - int(self.passes[0])

    def calibrate(self, chunks: tuple[int, ...] = (2, 4, 8), passes: int = 16, rounds: int = 10) -> int:
        """The number of passes per launch: the smallest, unless more of them keep the GPU busier (launches are slow on
        WSL).  The GPU may have other work at the same time, so the candidates take turns; see `consistently_faster`."""

        def pass_time(chunk: int) -> float:
            self.decode(1, chunk)  # all rows are idle: such a pass is shorter, but as hard to launch
            self.stream.synchronize()
            t = time.perf_counter()
            for _ in range(passes // chunk):
                while self.ahead > chunk:  # as in Engine._gpu_loop
                    cuda.flush(self.stream)
                    time.sleep(5e-5)
                self.decode(1, chunk)
            self.stream.synchronize()
            return (time.perf_counter() - t) / (passes // chunk * chunk)

        times = np.array([[pass_time(c) for c in chunks] for _ in range(rounds + 1)])[1:]  # the first captures graphs
        best = chunks[consistently_faster(times, 0.97)]
        self._drop_graphs("decode")
        log.info(
            "pass over the language model, by passes per launch: %s; using %d",
            ", ".join(f"{c}: {v * 1e6:.0f} us" for c, v in zip(chunks, np.median(times, 0))),
            best,
        )
        return best

    def _drop_graphs(self, kind: str) -> None:
        self.stream.synchronize()
        for key in [k for k in self._graphs if k[0] == kind]:
            self._graphs.pop(key).close()

    # ---- helpers ---------------------------------------------------------------------------------
    def prompt_embedding(self, text_ids, speech_ids) -> np.ndarray:
        """[sos] text [task] prompt-speech, exactly as Qwen2LM.inference assembles it."""
        e = self.speech_emb
        parts = [
            e[SOS][None],
            self.text_emb[torch.as_tensor(text_ids, dtype=torch.long)],
            e[TASK][None],
            e[torch.as_tensor(speech_ids, dtype=torch.long)],
        ]
        return torch.cat(parts).numpy()

    def score(self, emb: np.ndarray, slot: int = 0) -> torch.Tensor:
        """Teacher-forced logits [len(emb), 6761] through the very same kernels used for generation.  Asynchronous, but
        ordered with the caller's stream."""
        out, caller = [], torch.cuda.current_stream()
        self.stream.wait_stream(caller)
        with torch.cuda.stream(self.stream):
            for i in range(0, len(emb), self.MAX_ROWS):
                part = emb[i : i + self.MAX_ROWS]
                self._load_prompt(slot, np.arange(i, i + len(part)), part)
                self.graph("score", self.bucket(len(part)) * 8).launch()
                out.append(self.logits[: len(part), :SPEECH_VOCAB].clone())
            logits = torch.cat(out)
        caller.wait_stream(self.stream)
        return logits

    def generate(
        self,
        prompts: list[tuple[list[int], list[int]]],
        min_len: list[int],
        max_len: list[int],
        seeds: list[int],
        steps: int = 4,
        guesses: int | None = None,
    ) -> list[np.ndarray]:
        """Speaks (text ids, prompt speech ids) prompts as one batch.  Synchronous, for tests and training."""
        n = len(prompts)
        assert n <= min(self.slots, self.MAX_ROWS)
        self.stream.wait_stream(torch.cuda.current_stream())  # nothing may run next to a graph, see cuda.Graph
        self.prefill([(s, self.prompt_embedding(t, a)[:-1]) for s, (t, a) in enumerate(prompts)])
        rows = {}
        for s, (t, a) in enumerate(prompts):
            rows |= self.start(
                s, s, len(t) + len(a) + 1, a[-1] if len(a) else TASK, min_len[s], max_len[s], int(seeds[s])
            )
        self.set_rows(rows)
        while True:
            self.decode(n, steps, guesses)
            self.stream.synchronize()
            if (self.state[:n] >> 24).all():
                return [self.tokens[s, : self.state[s] & 0xFFFFFF].copy() for s in range(n)]
