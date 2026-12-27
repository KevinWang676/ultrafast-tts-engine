"""BigVGAN vocoder: latent vectors and speaker embeddings -> 24 kHz waveform, for one or several sentences at once.

The network is upstream's (indextts/BigVGAN/models.py) with the borders of its CUDA activation kernel.  Work is divided
along time so that everything a stage writes and reads again stays in the L2 cache; the pieces overlap, so that the
result does not depend on it.
"""

from __future__ import annotations

import ctypes as C

import numpy as np
import torch

from . import cuda

HOP, LATENT, GAP = 1024, 1280, 32
UPS = ((4, 8), (4, 8), (4, 4), (4, 4), (2, 4), (2, 4))  # stride, kernel
CHANNELS = (1536, 768, 384, 192, 96, 48, 24)
RATES = (1, 4, 16, 64, 256, 512, 1024)  # samples per latent vector behind conv_pre and each stage
KERNELS, DILATIONS = (11, 7, 3), (1, 3, 5)
SEGMENT = (512, 256, 128, 64, 64, 56)  # latent vectors per piece, by stage
SHAPE = {
    "STEPS": 6,
    "WARPS": 4,
    "RUN": 14,
}
# By stage: channels / 16 and positions / 8 per warp of the convolutions
TILE = ((2, 3), (2, 3), (2, 3), (2, 3), (3, 3), (2, 4))
ACT_WARPS = 4


class _Sig(C.Structure):
    _fields_ = [("at", C.c_uint64), ("stride", C.c_int), ("_", C.c_int)]


class _Batch(C.Structure):
    _fields_ = [("a", C.c_void_p), ("count", C.c_int), ("rate", C.c_int)]


class _Conv(C.Structure):
    _fields_ = [("y", _Sig), ("res", _Sig), ("out", _Sig), ("w", C.c_void_p), ("bias", C.c_void_p)] + [
        (n, C.c_int) for n in ("groups", "K", "d", "lead", "first", "count", "steps", "blocks")
    ]


class _Up(C.Structure):
    _fields_ = [("c", _Conv), ("seq", _Batch)] + [
        (n, C.c_int) for n in ("up", "channels", "lates", "bias_stride", "lo", "hi")
    ]


class _Act(C.Structure):
    _fields_ = [("x", _Sig), ("y", _Sig), ("a", C.c_void_p), ("b", C.c_void_p)] + [
        (n, C.c_int) for n in ("groups", "first", "count", "blocks")
    ]


class _Acts(C.Structure):
    _fields_ = [("c", _Act * 3), ("seq", _Batch)]


class _Merge(C.Structure):
    _fields_ = [("x", _Sig * 3), ("y", _Sig), ("seq", _Batch)] + [
        (n, C.c_int) for n in ("parts", "groups", "first", "count", "lo", "_")
    ]


class _Load(C.Structure):
    _fields_ = [("x", C.c_void_p), ("y", _Sig), ("seq", _Batch), ("groups", C.c_int), ("count", C.c_int)]


class _Post(C.Structure):
    _fields_ = [
        ("y", _Sig),
        ("w", C.c_void_p),
        ("wave", C.c_void_p),
        ("pcm", C.c_void_p),
        ("bias", C.c_float),
        ("_", C.c_int),
    ] + [
        ("seq", _Batch),
        ("first", C.c_int),
        ("count", C.c_int),
    ]


def _up(n: int, k: int) -> int:
    return -(-n // k) * k


class Vocoder:
    def __init__(
        self,
        sd: dict[str, torch.Tensor],
        stream: torch.cuda.Stream | None = None,
        defines=None,
        tokens: int = 816,
        places: int = 1,
    ):
        """sd: the `generator` weights of the checkpoint, on the GPU or not.  There is room for `tokens` latent vectors
        in up to `places` sentences."""
        self.stream, self.tokens, self.places = stream or torch.cuda.Stream(), tokens, places

        def weight(name):
            if name + ".weight" in sd:
                return sd[name + ".weight"].cuda().float()
            return torch._weight_norm(sd[name + ".weight_v"].cuda(), sd[name + ".weight_g"].cuda(), 0).float()

        def bias(name):
            return sd[name + ".bias"].cuda().float()

        taps = {}
        for k, n in (("UPF", "upsample.filter"), ("DNF", "downsample.lowpass.filter")):
            taps[k] = ",".join(f"{v:.9g}f" for v in sd[f"activation_post.{n}"].flatten().tolist())
        self.shape = {**SHAPE, **(defines or {})}
        convs = " ".join(f"CONV({m}, {n})" for m, n in sorted(set(TILE)))
        self.mod = cuda.Module("bigvgan.cu", {**taps, **self.shape, "CONVS": convs}, carveout=0)
        index = torch.zeros(256, dtype=torch.long)  # half word of a tile -> 16 row + input channel
        for r in range(16):
            for c in range(16):
                at = (((r & 7) * 4 + ((c & 7) >> 1)) * 4 + (c >> 3) * 2 + (r >> 3)) * 2 + (c & 1)
                index[at] = 16 * r + (2 * (c & 6) + (c & 1) + (2 if c > 7 else 0))
        self._index = index.cuda()

        # Input of the first two layers in two halves, both with the same weights.
        w = weight("conv_pre")
        self.pre = self._pack(torch.cat([w, w], 1), 2)
        self.ups = []
        for i, (u, k) in enumerate(UPS):
            w, taps, pad = weight(f"ups.{i}.0"), k // u, (k - u) // 2
            chans = _up(CHANNELS[i + 1], 32)
            p = torch.zeros(u, chans, w.shape[0], taps, device="cuda")
            for j in range(u):
                late = taps == 2 and j >= u // 2
                for t in range(taps):  # tap t reads the input at n + t - (1 if K = 2 and the phase is not late)
                    m = t - (1 if taps == 2 and not late else 0)
                    p[j, : w.shape[1], :, t] = w[:, :, j + pad - u * m].T
            if i == 0:
                p = torch.cat([p, p], 2)
            self.ups.append(self._pack(p.flatten(0, 1), 2))
        self.res = []
        for i in range(len(UPS)):
            stage = []
            for j in (2, 1, 0):  # the longest kernel first, as in KERNELS
                name, layers = f"resblocks.{i * 3 + j}", []
                for m in range(3):
                    for half in (0, 1):
                        snake, conv = f"{name}.activations.{2 * m + half}.act.", f"{name}.convs{half + 1}.{m}"
                        a, b = (torch.exp(sd[snake + n].cuda().float()) for n in ("alpha", "beta"))
                        rest = map(self._padded, (bias(conv), a, 1 / (b + 1e-9)))
                        layers.append((self._pack(weight(conv), TILE[i][0]), *rest))
                stage.append(layers)
            self.res.append(stage)
        a, b = (torch.exp(sd[f"activation_post.act.{n}"].cuda().float()) for n in ("alpha", "beta"))
        self.post_act = self._padded(a), self._padded(1 / (b + 1e-9))
        self.post_w = torch.nn.functional.pad(weight("conv_post")[0], (0, 0, 0, 8)).T.contiguous()  # [7, 32]
        self.post_b = bias("conv_post").item()
        # Conditioning on the speaker is a bias of its own for every sentence.
        names = ["cond_layer", *(f"conds.{i}" for i in range(6))]
        own = [bias("conv_pre"), *(bias(f"ups.{i}.0") for i in range(6))]
        self.cond_w = torch.cat([sd[n + ".weight"].cuda().float()[..., 0] for n in names])
        self.cond_b = torch.cat([bias(n) + b for n, b in zip(names, own)])
        # Only one batch at a time is on the GPU, so all plans work in the same memory.
        self.z = torch.zeros(tokens, LATENT, device="cuda")
        self.starts = torch.zeros(places + 1, dtype=torch.int32, device="cuda")
        self.bias = torch.zeros(places, sum(CHANNELS), device="cuda")
        self.wave = torch.zeros(tokens * HOP, device="cuda")
        self.pcm = torch.zeros(tokens * HOP, dtype=torch.int16, device="cuda")
        self._arena = torch.empty(_Plan(self, tokens, places).size, dtype=torch.uint8, device="cuda")
        self._plans: dict[tuple[int, int], _Plan] = {}
        torch.cuda.current_stream().synchronize()  # the weights came on this stream, kernels run on another one

    @staticmethod
    def _padded(v: torch.Tensor) -> torch.Tensor:
        return torch.nn.functional.pad(v, (0, _up(len(v), 32) - len(v)))

    def _pack(self, w: torch.Tensor, mt: int) -> tuple[torch.Tensor, int]:
        """[out, in, taps] -> fp16 [out / 16 mt][steps][mt][256] in the order of the tensor cores; number of steps"""
        out, inp, k = w.shape
        w = torch.nn.functional.pad(w, (0, 0, 0, _up(inp, 16) - inp, 0, _up(out, 16 * mt) - out))
        w = w.view(-1, mt, 16, _up(inp, 16) // 16, 16, k).permute(0, 3, 5, 1, 2, 4).flatten(-2)[..., self._index]
        w = w.flatten(1, 2).half()
        steps = _up(w.shape[1], self.shape["STEPS"])
        return torch.nn.functional.pad(w, (0, 0, 0, 0, 0, steps - w.shape[1])).contiguous(), steps

    def voice(self, speaker: torch.Tensor) -> torch.Tensor:
        """Speaker embedding [512] -> what a sentence needs of it.  Computed for one voice at a time: in a matrix
        product the last bits depend on what else is in it."""
        return torch.addmv(self.cond_b, self.cond_w, speaker.float())

    def warm_up(self) -> None:
        """Captures the graphs for a single sentence of any length."""
        for tokens in sorted({self._bucket(n) for n in range(1, self.tokens + 1)}):
            self._plan(tokens, 1).capture()

    def _bucket(self, tokens: int) -> int:
        return min(_up(tokens, 8 if tokens <= 256 else 16), self.tokens)

    def _plan(self, tokens: int, places: int) -> _Plan:
        key = tokens, places
        if key not in self._plans:
            self._plans[key] = _Plan(self, tokens, places, self._arena)
        return self._plans[key]

    def __call__(self, latents: list[torch.Tensor], voices: list[torch.Tensor]) -> list[int]:
        """latents: [n, 1280] each; voices: see `voice`; both complete, or computed on `stream`.  Leaves the waveforms,
        one behind the other, in `wave` (fp32) and `pcm` (int16), where the next call overwrites them, and returns where
        each one begins and the last one ends.  Asynchronous on `stream`."""
        starts = [0]
        for z in latents:
            starts.append(starts[-1] + len(z))
        count, total = len(latents), starts[-1]
        plan = self._plan(self._bucket(total), next(m for m in (1, 2, 4, 8, 16) if m >= count))
        starts += [plan.tokens] * (plan.places - count)
        with torch.cuda.stream(self.stream):
            for i, (z, v) in enumerate(zip(latents, voices)):
                self.z[starts[i] : starts[i + 1]] = z
                self.bias[i] = v
            cuda.upload(np.array(starts, np.int32), self.starts[: len(starts)])
            plan.run()
        return [n * HOP for n in starts[: count + 1]]


class _Plan:
    """All launches for up to `tokens` latent vectors in up to `places` sentences.  Without an arena it only finds out
    how large that has to be."""

    def __init__(self, v: Vocoder, tokens: int, places: int, arena: torch.Tensor | None = None):
        self.v, self.tokens, self.places, self.list, self.graph = v, tokens, places, [], None
        self.span = 8 * 4 * v.shape["WARPS"]
        self.rows = [r * tokens + GAP * (places + 1) for r in RATES]
        self.size, self._at, self._base = 0, 0, arena.data_ptr() if arena is not None else 1 << 40
        self._build()
        assert arena is None or self.size <= len(arena)

    # ---- memory
    def _signal(self, groups: int, first: int, count: int, bytes_: int) -> _Sig:
        """Room for the positions first ... first + count - 1; kernels read a little further on both sides."""
        base, room = self._at, 64 + count + 128
        self._at += _up((groups * room) * 16 * bytes_, 256)
        self.size = max(self.size, self._at)
        return _Sig(self._base + base + (64 - first) * 16 * bytes_, room, 0)

    def _seq(self, stage: int) -> _Batch:
        return _Batch(self.v.starts.data_ptr(), self.places, RATES[stage])

    def _add(self, name: str, blocks: int, threads: int, args) -> None:
        self.list.append((self.v.mod[name], blocks, threads, args))

    # ---- launches
    def _upsample(self, i: int, y: _Sig, out: _Sig, first: int, count: int, lo: int, hi: int) -> None:
        """Layer i of 0 (conv_pre), 1 ... 6 (stages): the outputs lo ... hi - 1, which belong to inputs from `first`"""
        v = self.v
        w, steps = v.pre if i == 0 else v.ups[i - 1]
        up, taps = (1, 7) if i == 0 else (UPS[i - 1][0], UPS[i - 1][1] // UPS[i - 1][0])
        lead = -3 if i == 0 else 1 - taps
        c = _Conv(y=y, out=out, w=w.data_ptr(), bias=v.bias.data_ptr() + 4 * sum(CHANNELS[:i]), K=taps, d=1, lead=lead)
        c.first, c.count, c.steps = first, count, steps
        c.groups = (2 * LATENT if i == 0 else CHANNELS[i - 1] * (1 + (i == 1))) // 16
        blocks = -(-count // (self.span)) * w.shape[0]
        self._add(
            "bv_up",
            blocks,
            32 * self.v.shape["WARPS"],
            _Up(c, self._seq(max(i - 1, 0)), up, CHANNELS[i], int(taps == 2), v.bias.shape[1], lo, hi),
        )

    def _merge(self, i: int, parts, y: _Sig, first: int, count: int, lo=False) -> None:
        g = _up(CHANNELS[i], 16) // 16
        m = _Merge(
            (_Sig * 3)(*(list(parts) + [parts[0]] * (3 - len(parts)))),
            y,
            self._seq(i),
            len(parts),
            g,
            first,
            count,
            int(lo),
            0,
        )
        self._add("bv_merge", -(-count // 64) * g, 128, m)

    def _build(self) -> None:
        v, S = self.v, self.rows
        y = self._signal(2 * LATENT // 16, 0, S[0], 2)
        self._add("bv_load", -(-S[0] // 8), 128, _Load(v.z.data_ptr(), y, self._seq(0), LATENT // 16, S[0]))
        x = self._signal(CHANNELS[0] // 16, 0, S[0], 4)
        self._upsample(0, y, x, GAP, S[0] - 2 * GAP, 0, S[0])
        y = self._signal(2 * CHANNELS[0] // 16, 0, S[0], 2)
        self._merge(0, [x], y, 0, S[0], lo=True)
        top = self._at  # outputs of the stages alternate between two places
        keep = [y]
        widest = max(_up(CHANNELS[i + 1], 32) * (S[i + 1] + 192) for i in range(5)) * 2 + 4096
        for i in range(len(UPS)):
            self._at = top + widest * (i % 2)
            g = _up(CHANNELS[i + 1], 16 * 2 if i == 5 else 16) // 16
            out = self._signal(g, 0, S[i + 1], 2) if i < 5 else None
            pieces = -(-self.tokens // SEGMENT[i])
            lo, hi = GAP, S[i + 1] - GAP
            cuts = [lo + (hi - lo) * p // pieces for p in range(pieces + 1)]
            for p0, p1 in zip(cuts, cuts[1:]):
                self._at = top + 2 * widest
                self._stage(i, keep[-1], out, p0, p1)
            keep.append(out)

    def _stage(self, i: int, y_in: _Sig, y_out: _Sig | None, p0: int, p1: int) -> None:
        S, ch, last = self.rows[i + 1], CHANNELS[i + 1], i == 5
        g, (mt, nt) = _up(ch, 32 if last else 16) // 16, TILE[i]

        def inside(a, b):
            return max(a, GAP), min(b, S - GAP)

        def wide(a, b):
            return max(a, 0), min(b, S)

        # For every kernel, from the last layer to the first: ranges of the outputs of both activations and convolutions
        need = []
        for K in KERNELS:
            e, rows = inside(p0 - 9 * last, p1 + 9 * last), []
            for d in reversed(DILATIONS):
                y2 = wide(e[0] - K // 2, e[1] + K // 2)
                t = inside(y2[0] - 6, y2[1] + 6)
                y1 = wide(t[0] - K // 2 * d, t[1] + K // 2 * d)
                rows.append((y1, t, y2, e))
                e = inside(y1[0] - 6, y1[1] + 6)
            need.append((e, rows[::-1]))
        a, b = min(n[0][0] for n in need), max(n[0][1] for n in need)
        x0 = self._signal(g, a, b - a, 4)
        # Input positions t of the samples a ... b: GAP (s + 1) + (q - GAP (s + 1)) / up for a sentence s
        up = UPS[i][0]
        t0 = (a + (up - 1) * GAP) // up
        t1 = -(-(b + (up - 1) * GAP * self.places) // up)
        self._upsample(i + 1, y_in, x0, max(t0, GAP), min(t1, self.rows[i] - GAP) - max(t0, GAP), a, b)
        ya, yb = max(0, a - 32), min(S, b + 32)
        xs, ts, ys = ([self._signal(g, ya, yb - ya, n) for _ in KERNELS] for n in (4, 4, 2))
        n_act = 2 * ACT_WARPS * self.v.shape["RUN"]
        for m, d in enumerate(DILATIONS):
            for half in (0, 1):
                acts, convs = _Acts(seq=self._seq(i + 1)), (_Conv * 3)()
                for j, K in enumerate(KERNELS):
                    (w, steps), bias, alpha, beta = self.v.res[i][j][2 * m + half]
                    r = need[j][1][m]
                    source = (x0 if m == 0 else xs[j]) if half == 0 else ts[j]
                    first, end = r[2 * half]
                    acts.c[j] = _Act(
                        source,
                        ys[j],
                        alpha.data_ptr(),
                        beta.data_ptr(),
                        g,
                        first,
                        end - first,
                        -(-(end - first) // n_act) * g,
                    )
                    first, end = r[2 * half + 1]
                    dil = 1 if half else d
                    blocks = -(-(end - first) // (8 * nt * self.v.shape["WARPS"])) * w.shape[0]
                    res = (x0 if m == 0 else xs[j]) if half else _Sig()
                    convs[j] = _Conv(
                        ys[j],
                        res,
                        xs[j] if half else ts[j],
                        w.data_ptr(),
                        bias.data_ptr(),
                        g,
                        K,
                        dil,
                        -(K // 2) * dil,
                        first,
                        end - first,
                        steps,
                        blocks,
                    )
                self._add("bv_act", sum(c.blocks for c in acts.c), 32 * ACT_WARPS, acts)
                self._add(
                    f"bv_conv_{mt}_{nt}" + ("_res" if half else ""),
                    sum(c.blocks for c in convs),
                    32 * self.v.shape["WARPS"],
                    convs,
                )
        if not last:
            # Zeros in front of the first sentence and behind the last one belong to the first and last piece.
            a, b = 0 if p0 == GAP else p0, S if p1 == S - GAP else p1
            self._merge(i + 1, xs, y_out, a, b - a)
            return
        acts = _Acts(seq=self._seq(6))
        first, end = wide(p0 - 3, p1 + 3)
        blocks = -(-(end - first) // n_act) * g
        for j in range(3):
            acts.c[j] = _Act(
                xs[j],
                ys[0],
                self.v.post_act[0].data_ptr(),
                self.v.post_act[1].data_ptr(),
                g,
                first,
                end - first,
                blocks,
            )
        self._add("bv_act_mean", blocks, 32 * ACT_WARPS, acts)
        post = _Post(
            ys[0],
            self.v.post_w.data_ptr(),
            self.v.wave.data_ptr(),
            self.v.pcm.data_ptr(),
            self.v.post_b,
            0,
            self._seq(6),
            p0,
            p1 - p0,
        )
        self._add("bv_post", -(-(p1 - p0) // (64 * 16)), 64, post)

    def launch(self) -> None:
        for kernel, blocks, threads, args in self.list:
            kernel(self.v.stream, blocks, threads, args)

    def capture(self) -> None:
        if self.graph is None:
            with cuda.Graph(self.v.stream) as graph:
                self.launch()
            self.graph = graph

    def run(self) -> None:
        if self.graph is None:
            self.launch()
        else:
            self.graph.launch()
