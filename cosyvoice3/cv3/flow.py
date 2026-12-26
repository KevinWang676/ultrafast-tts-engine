"""Flow-matching decoder (speech tokens -> mel) on packed variable-length batches.

Same mathematics as CausalMaskedDiffWithDiT.inference(streaming=False, finalize=True): 10 cosine-spaced Euler steps with
classifier-free guidance 0.7 and the model's fixed noise.  What changes is the execution:
  * the conditional and unconditional branches of many sequences are packed back to back, each rounded up to 32 tokens,
    so there is hardly any padding to pay for;
  * AdaLN parameters depend only on the diffusion step and are tabulated once;
  * the time-independent part of the input projection is computed once per sequence instead of once per step;
  * a solve is one CUDA graph of hand-written kernels (kernels/dit.cu), 158 per step.
"""

from __future__ import annotations

import ctypes as C
import functools

import numpy as np
import torch
import torch.nn.functional as F

from . import cuda

DIM, DEPTH, HEADS, MEL, STEPS, TAPS = 1024, 22, 16, 80, 10, 31
CFG = 0.7
UNIT, CELL = 16, 32  # tokens per row of tiles / alignment of sequences

_lane, _word, _half = np.meshgrid(np.arange(32), np.arange(4), np.arange(2), indexing="ij")
_ROW, _COL = (
    torch.from_numpy(_lane // 4 + 8 * (_word & 1)),
    torch.from_numpy(2 * (_lane % 4) + 8 * (_word >> 1) + _half),
)


def tiles(m: torch.Tensor) -> torch.Tensor:
    """[R, C] -> [R / 16, C / 16, 32 lanes, 4 words, 2], the storage order of the kernels."""
    r, c = m.shape
    return m.reshape(r // 16, 16, c // 16, 16).transpose(1, 2)[:, :, _ROW, _COL].contiguous()


def _lane_channels(tile: np.ndarray) -> torch.Tensor:
    """Channels handled by lanes p = 0..3 in the given 16-channel tiles: [..., 4, 4]"""
    p = np.arange(4)[:, None]
    return torch.from_numpy(np.asarray(tile)[..., None, None] * 16 + 2 * p + np.array([0, 1, 8, 9]))


def _up(a: int, b: int) -> int:
    return -(-a // b)


class _Extra(C.Structure):
    _fields_ = [("bias", C.c_void_p), ("rope", C.c_void_p), ("key_offset", C.c_void_p), ("batch", C.c_void_p)]


class FlowDecoder:
    MAX_TOKENS = 10240  # packed DiT tokens (2 per mel frame)
    MAX_FRAMES = MAX_TOKENS // 2  # longest sequence, prompt included
    MAX_SEQUENCES = 64  # 2 per utterance
    KEY_OFFSET = 128  # rotary keys with a larger constant offset are split into two fp16 words
    SHAPES = ((2, 2), (3, 2), (4, 2))  # tiles per warp in the matrix products
    GRIDS = ((2, 4), (4, 2), (3, 4), (4, 3), (2, 2), (2, 6), (6, 2), (1, 4), (4, 1))  # warps per block
    BATCH = np.dtype(  # struct Batch in dit.cu
        [
            ("cells", "i4"),
            ("frames", "i4"),
            ("cell_seq", "i4", MAX_TOKENS // CELL),
            ("seq", "i4", (MAX_SEQUENCES + 1, 4)),
            ("token", "i4", (2, MAX_FRAMES)),
            ("attention", "i4", (2, 513)),
        ]
    )

    def __init__(
        self,
        sd: dict[str, torch.Tensor],
        rand_noise: torch.Tensor,
        *,
        device="cuda",
        stream: torch.cuda.Stream | None = None,
    ):
        dev = self.device = torch.device(device)
        self.stream = stream or torch.cuda.Stream(dev)
        self.mod = cuda.Module("dit.cu")
        self.blocks = torch.cuda.get_device_properties(dev).multi_processor_count

        def g(k):
            return sd[k].to(dev, torch.float32)

        def packed(w):
            return tiles(w.to(torch.float16))

        self.noise = rand_noise.to(dev, torch.float32).reshape(MEL, -1).T.contiguous()  # [15000, 80]
        self.token_emb = g("input_embedding.weight")
        self.look = [g(f"pre_lookahead_layer.conv{i}.{p}") for i in (1, 2) for p in ("weight", "bias")]
        self.spk = g("spk_embed_affine_layer.weight"), g("spk_embed_affine_layer.bias")
        e = "decoder.estimator."
        proj = g(e + "input_embed.proj.weight")  # x | cond | mu | spk
        w_x, self.w_cond, self.w_mu, self.w_spk = (proj[:, i * MEL : (i + 1) * MEL].contiguous() for i in range(4))
        self.b_in = g(e + "input_embed.proj.bias")
        self.w_x = w_x[_lane_channels(np.arange(DIM // 16))].permute(0, 3, 1, 2).contiguous()  # [64, 80, 4, 4]

        def conv(name):
            w = g(name + ".weight").transpose(1, 2).reshape(DIM, TAPS * DIM // HEADS)
            return packed(w), g(name + ".bias")

        self.conv = [conv(e + f"input_embed.conv_pos_embed.conv{i}.0") for i in (1, 2)]
        # --- schedule, reproduced with the same fp32 accumulation as solve_euler ------------------
        span = 1 - torch.cos(torch.linspace(0, 1, STEPS + 1, device=dev) * 0.5 * torch.pi)
        t, dt, ts, dts = span[0], span[1] - span[0], [], []
        for k in range(1, STEPS + 1):
            ts.append(t)
            dts.append(dt)
            t = t + dt
            if k < STEPS:
                dt = span[k + 1] - t
        self.dt = [float(d) for d in dts]
        freq = torch.exp(torch.arange(128, device=dev).float() * -(np.log(10000) / 127))
        arg = 1000 * torch.stack(ts)[:, None] * freq[None]
        temb = torch.cat([arg.sin(), arg.cos()], -1)
        for i in (0, 2):
            temb = F.silu(
                F.linear(temb, g(e + f"time_embed.time_mlp.{i}.weight"), g(e + f"time_embed.time_mlp.{i}.bias"))
            )

        def modulation(name, parts):
            """[parts, STEPS, DIM]"""
            m = F.linear(temb, g(name + ".weight"), g(name + ".bias"))
            return m.reshape(STEPS, parts, DIM).transpose(0, 1).contiguous()

        self.ada, self.w, self.b, self.split = [], [], [], []
        for i in range(DEPTH):
            p = f"{e}transformer_blocks.{i}."
            shift_a, scale_a, gate_a, shift_m, scale_m, gate_m = modulation(p + "attn_norm.linear", 6)
            self.ada.append(tuple(x.contiguous() for x in (1 + scale_a, gate_a, 1 + scale_m, gate_m)))
            qkv = torch.cat([g(p + f"attn.to_{c}.weight") for c in "qkv"])
            self.w.append(
                (
                    packed(qkv),
                    *(packed(g(p + n)) for n in ("attn.to_out.0.weight", "ff.ff.0.0.weight", "ff.ff.2.weight")),
                )
            )
            # Shifts are folded into per-step biases (see kernels/dit.cu).  A constant added to every key cannot change
            # a softmax, so the key bias is dropped for the heads without rotary positions (all but head 0).
            b_qkv = F.linear(shift_a, qkv, torch.cat([g(p + f"attn.to_{c}.bias") for c in "qkv"]))
            b_qkv[:, DIM + DIM // HEADS : 2 * DIM] = 0
            b_ff = F.linear(shift_m, g(p + "ff.ff.0.0.weight"), g(p + "ff.ff.0.0.bias"))
            self.split.append(b_qkv[:, DIM : DIM + DIM // HEADS].abs().max().item() > self.KEY_OFFSET)
            self.b.append((b_qkv.contiguous(), g(p + "attn.to_out.0.bias"), b_ff.contiguous(), g(p + "ff.ff.2.bias")))
        scale, shift = modulation(e + "norm_out.linear", 2)
        self.out_scale = (1 + scale).contiguous()
        w_out = g(e + "proj_out.weight")
        lanes = np.arange(8)[:, None] * 8 + np.arange(8)  # tile of lanes 4 q .. 4 q + 3 in round j
        self.w_out = w_out[:, _lane_channels(lanes)].contiguous()  # [80, 8, 8, 4, 4]
        self.b_out = F.linear(shift, w_out, g(e + "proj_out.bias")).contiguous()  # [STEPS, 80]
        pos = torch.arange(self.MAX_FRAMES + 512, device=dev).float()[:, None] * g(e + "rotary_embed.inv_freq")[None]
        self.rope = torch.stack([pos.cos(), pos.sin()], -1).contiguous()
        N = self.MAX_TOKENS

        def z(*s, dt=torch.float32):
            return torch.zeros(*s, dtype=dt, device=dev)

        half = torch.float16
        self.xt, self.static = z(self.MAX_FRAMES, MEL), z(self.MAX_FRAMES, DIM)
        self.h, self.x = z(N, DIM), z(N, DIM)
        self.y, self.o, self.a = z(N, DIM, dt=half), z(N, DIM, dt=half), z(N, DIM, dt=half)
        self.qkv = z(N + CELL, 3 * DIM, dt=half)  # attention reads ahead by up to one cell
        self.ff, self.key_offset = z(N, 2 * DIM, dt=half), z(N, DIM // HEADS, dt=half)
        self.batch = z(self.BATCH.itemsize, dt=torch.uint8)
        self._graphs: dict[int, cuda.Graph] = {}
        cuda.drain()

    # ---- batches ---------------------------------------------------------------------------------
    @staticmethod
    def bucket(tokens: int) -> int:
        step = 64 if tokens <= 1024 else 128 if tokens <= 2048 else 256 if tokens <= 4096 else 512
        return _up(tokens, step) * step

    @staticmethod
    def tokens(frames: list[int]) -> int:
        """Packed size of a batch of sequences with these lengths."""
        return sum(2 * CELL * _up(f, CELL) for f in frames)

    @classmethod
    def fits(cls, frames: list[int]) -> bool:
        return (
            bool(frames)
            and min(frames) > 0
            and cls.tokens(frames) <= cls.MAX_TOKENS
            and 2 * len(frames) <= cls.MAX_SEQUENCES
        )

    def _describe(self, frames: list[int]) -> np.ndarray:
        """Host side of struct Batch."""
        b = np.zeros((), self.BATCH)
        cell = row = 0
        lengths = []  # of the sequence that owns each cell
        for j, n in enumerate(frames):
            for branch in (0, 1):
                k = _up(n, CELL)
                b["seq"][2 * j + branch] = cell * CELL, n, row, branch == 0
                b["cell_seq"][cell : cell + k] = 2 * j + branch
                b["token"][branch, row : row + n] = cell * CELL + np.arange(n)
                lengths += [n] * k
                cell += k
            row += n
        b["cells"], b["frames"] = cell, row
        b["seq"][2 * len(frames)] = cell * CELL, 0, 0, 0  # owns the rest of the bucket
        b["cell_seq"][cell:] = 2 * len(frames)
        # Attention items (head, unit) in contiguous runs of equal cost, one run per block.  Split keys double the work
        # of the first of the two products for head 0, which takes twice as long as the second (f32 against f16
        # accumulation).
        rounds = np.repeat((np.array(lengths) + 63) // 64, CELL // UNIT)
        for split in (0, 1):
            cost = np.concatenate(
                [[0], np.cumsum(np.concatenate([rounds * (5 if split and h == 0 else 3) + 1 for h in range(HEADS)]))]
            )
            b["attention"][split, : self.blocks + 1] = np.searchsorted(
                cost, cost[-1] * np.arange(self.blocks + 1) / self.blocks - 0.5
            )
        return b

    def _load(self, items) -> tuple[int, list[int]]:
        """Fills x_t, `static` and the batch descriptor; returns (tokens in the bucket, first row of each item)."""
        lens = [len(t) for t, _, _ in items]
        # Few different sizes: cuDNN needs 2 ms to plan the two convolutions for a new one, and keeps all plans.
        size = 1 << (len(items) - 1).bit_length(), _up(max(lens), 256) * 256
        emb = torch.zeros(*size, MEL, device=self.device)
        for i, (t, _, _) in enumerate(items):
            emb[i, : lens[i]] = self.token_emb[t.clamp(min=0)]
        w1, b1, w2, b2 = self.look
        h = F.leaky_relu(F.conv1d(F.pad(emb.transpose(1, 2), (0, 3)), w1, b1))
        h = F.conv1d(F.pad(h, (2, 0)), w2, b2).transpose(1, 2) + emb
        spk = F.linear(
            F.linear(F.normalize(torch.stack([s for _, _, s in items]), dim=1), *self.spk), self.w_spk, self.b_in
        )
        rows, row = [], 0
        for i, (_, mel, _) in enumerate(items):
            n = 2 * lens[i]
            st = F.linear(h[i, : lens[i]].repeat_interleave(2, 0), self.w_mu) + spk[i]
            st[: len(mel)] += F.linear(mel, self.w_cond)
            self.static[row : row + n] = st
            self.xt[row : row + n] = self.noise[:n]
            rows.append(row)
            row += n
        cuda.upload(self._describe([2 * n for n in lens]).reshape(1).view(np.uint8), into=self.batch)
        return self.bucket(self.tokens([2 * n for n in lens])), rows

    # ---- execution -------------------------------------------------------------------------------
    @functools.cache  # noqa: B019 - there is only one instance
    def _plan(self, post: str, M: int, P: int, K: int) -> tuple[str, int, int]:
        """Kernel and warp grid for an M x P product (in units of 16) with K terms.

        Tensor cores and L2 cache are both close to saturated, so the estimate combines the time each of them needs: the
        busiest SM performs `passes` patches; every patch reads its rows and columns once.  Constants: 16 cycles per 16
        x 8 x 16 product and SM quarter at 2.5 GHz, 5 TB/s from L2 (both measured on the RTX 4090)."""
        best = None
        for tm, tp in self.SHAPES:
            name = f"flow_{post}_{tm}x{tp}"
            for gm, gp in self.GRIDS:
                if gm * gp * 32 > self.mod[name].info()["max_threads"]:
                    continue
                patches = _up(M, gm * tm) * _up(P, gp * tp)
                compute = _up(patches, self.blocks) * K * tm * tp * 2 * 16 * _up(gm * gp, 4) / 2.5e3
                fetch = patches * (gm * tm + gp * tp) * K * 512 / 5e6
                cost = max(compute, fetch) + 0.4 * min(compute, fetch)
                if best is None or cost < best[0]:
                    best = cost, (name, gm, gp)
        return best[1]

    def _product(self, post: str, y, w, out, N: int, bias=None) -> None:
        p, k = w.shape[:2]
        name, gm, gp = self._plan(post, N // UNIT, p, k)

        def ptr(t):
            return None if t is None else t.data_ptr()

        extra = _Extra(ptr(bias), ptr(self.rope), ptr(self.key_offset), ptr(self.batch))
        self.mod[name](self.stream, self.blocks, gm * gp * 32, y, w, out, N // UNIT, p, k, gm, gp, extra)

    def _step(self, s: int, N: int) -> None:
        def run(name, blocks, warps, *args):
            return self.mod[name](self.stream, blocks, warps * 32, *args)

        # As many warps per block as the register file holds; whole multiples of the 4 schedulers of an SM.
        def fill(name, *args):
            return run(name, self.blocks, min(16, self.mod[name].info()["max_threads"] // 128 * 4), *args)

        M, x, y, o = N // UNIT, self.x, self.y, self.o
        run("flow_embed", 2 * M, 8, self.xt, self.w_x, self.static, self.b_in, self.h, y, self.batch, M)
        fill("flow_conv1", y, *self.conv[0], self.h, o, self.batch, M)
        fill("flow_conv2", o, *self.conv[1], self.h, x, self.batch, M)
        previous = (cuda.NULL,) * 3  # output, bias and gate of the sublayer before
        for i in range(DEPTH):
            scale_a, gate_a, scale_m, gate_m = (t[s] for t in self.ada[i])
            (w_qkv, w_o, w_1, w_2), (b_qkv, b_o, b_1, b_2) = self.w[i], self.b[i]
            split = "_split" if self.split[i] else ""
            run("flow_norm", 2 * M, 4, x, previous[0], y, *previous[1:], scale_a, M)
            self._product("qkv" + split, y, w_qkv, self.qkv, N, b_qkv[s])
            fill("flow_attention" + split, self.qkv, self.key_offset, self.a, self.batch)
            self._product("linear", self.a, w_o, o, N)
            run("flow_norm", 2 * M, 4, x, o, y, b_o, gate_a, scale_m, M)
            self._product("gelu", y, w_1, self.ff, N, b_1[s])
            self._product("linear", self.ff, w_2, o, N)
            previous = o, b_2, gate_m
        run(
            "flow_euler",
            _up(N, 16),
            8,
            self.xt,
            x,
            *previous,
            self.out_scale[s],
            self.w_out,
            self.b_out[s],
            self.batch,
            self.dt[s],
        )

    def graph(self, N: int) -> cuda.Graph:
        """All steps for a packed batch of up to N tokens."""
        if N not in self._graphs:
            g = cuda.Graph(self.stream)
            with g:
                for s in range(STEPS):
                    self._step(s, N)
            self._graphs[N] = g
        return self._graphs[N]

    @torch.inference_mode()
    def solve(self, items: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]) -> list[torch.Tensor]:
        """items: (tokens = prompt + generated [n], prompt mel [2p, 80], speaker embedding [192]), all on the GPU.
        Returns the generated part of each mel, [2n - 2p, 80].  Asynchronous, but ordered with the caller's stream."""
        if not self.fits([2 * len(t) for t, _, _ in items]):
            raise ValueError(f"flow batch exceeds its budget: {[2 * len(t) for t, _, _ in items]} frames")
        caller = torch.cuda.current_stream()
        self.stream.wait_stream(caller)
        with torch.cuda.stream(self.stream):
            N, rows = self._load(items)
            self.graph(N).launch()
            out = [self.xt[r + len(mel) : r + 2 * len(t)].clone() for r, (t, mel, _) in zip(rows, items)]
        caller.wait_stream(self.stream)
        return out
