"""HiFT vocoder (mel -> 24 kHz waveform) for padded batches, numerically equivalent to CausalHiFTGenerator.inference.

Every convolution is causal on the left, so right padding cannot leak into a shorter sequence.  The three places that do
look right are handled per sequence: zero look-ahead in `conv_pre`/`f0_predictor` (the mel is zero padded), the
reflected tail of the source STFT, and the overlap-add envelope of the final inverse STFT.
"""

from __future__ import annotations

import ctypes as C

import numpy as np
import torch
import torch.nn.functional as F

from . import cuda

MEL, HOP, SR = 80, 480, 24000
UPS = ((8, 16, 256), (5, 11, 128), (3, 7, 64))  # rate, kernel, channels
KERNELS, DILATIONS, SRC_KERNELS = (3, 7, 11), (1, 3, 5), (7, 7, 11)
NFFT, NHOP = 16, 4
PAD = 64  # as in hift.cu: zeros in front of an activated signal
WARPS = {256: 8, 128: 4, 64: 2}  # per block, by channels
TILES = {256: (8, 10, 12), 128: (12,), 64: (12,)}  # samples per lane, by channels


class _Conv(C.Structure):
    _fields_ = [
        *((n, C.c_void_p) for n in ("x", "w", "bias", "res", "out", "y", "alpha")),
        *((n, C.c_int) for n in ("C", "L", "K", "d")),
    ]


def _fold(sd: dict[str, torch.Tensor], name: str) -> torch.Tensor:
    if name + ".weight" in sd:
        return sd[name + ".weight"].double()
    g, v = (sd[f"{name}.parametrizations.weight.original{i}"].double() for i in (0, 1))
    return g * v / v.flatten(1).norm(dim=1).view(-1, 1, 1)


class Vocoder:
    MAX_FRAMES, BUDGET = 4096, 2048  # longest sequence (82 s); padded frames per batch of several, and per CUDA graph
    BATCHES = (1, 2, 4, 8, 16)

    def __init__(
        self,
        sd: dict[str, torch.Tensor],
        sine_noise: torch.Tensor,
        *,
        device="cuda",
        stream: torch.cuda.Stream | None = None,
    ):
        dev = self.device = torch.device(device)
        self.stream = stream or torch.cuda.Stream(dev)
        self.mod, self.processors = cuda.Module("hift.cu"), torch.cuda.get_device_properties(dev).multi_processor_count

        def f32(n):
            return (_fold(sd, n).to(dev, torch.float32), sd[n + ".bias"].to(dev, torch.float32))

        # The harmonic phase is a cumulative sum of f0 over the whole segment, so it amplifies the last bits of f0 (1
        # ulp in the weights costs 20 dB against upstream).  Upstream folds the f0 predictor's fp64 weights on the GPU,
        # where torch._weight_norm only has fp32 accuracy; using the very same function reproduces its effective
        # weights.
        def f64(n):
            return sd[f"f0_predictor.condnet.{n}"].to(dev, torch.float64)

        self.f0 = []
        for i in range(0, 10, 2):
            v, scale = (f64(f"{i}.parametrizations.weight.original{j}") for j in (1, 0))
            w = torch._weight_norm(v, scale, 0)
            t = self._tiles(w)
            pairs = torch.stack([t.float(), (t - t.float()).float()])  # see hift_f0_conv
            self.f0.append((pairs, f64(f"{i}.bias"), *w.shape[1:]))
        self.f0_out = [sd[f"f0_predictor.classifier.{p}"].to(dev, torch.float64) for p in ("weight", "bias")]
        self.src_w, self.src_b = (sd[f"m_source.l_linear.{p}"].to(dev, torch.float32) for p in ("weight", "bias"))
        self.sine_noise = sine_noise.reshape(-1, 9)[: self.MAX_FRAMES * HOP].to(dev, torch.float32)
        self.mel = torch.zeros(self.MAX_FRAMES * MEL, device=dev)
        self.lens = torch.zeros(self.BATCHES[-1], dtype=torch.int64, device=dev)
        self.wave = torch.zeros(self.BUDGET * HOP, device=dev)
        self.pre, self.post = f32("conv_pre"), f32("conv_post")
        self.ups = [self._polyphase(*f32(f"ups.{i}"), u) for i, (u, _, _) in enumerate(UPS)]
        self.downs = [f32(f"source_downs.{i}") for i in range(3)]

        def tiles(name):
            w, b = f32(name)
            return self._tiles(w), b

        def res(p):
            return [
                (
                    tiles(f"{p}.convs1.{j}"),
                    tiles(f"{p}.convs2.{j}"),
                    sd[f"{p}.activations1.{j}.alpha"].to(dev).float(),
                    sd[f"{p}.activations2.{j}.alpha"].to(dev).float(),
                )
                for j in range(3)
            ]

        self.src_res = [res(f"source_resblocks.{i}") for i in range(3)]
        self.res = [[res(f"resblocks.{i * 3 + j}") for j in range(3)] for i in range(3)]
        n = torch.arange(NFFT, dtype=torch.float64)
        win = 0.5 - 0.5 * torch.cos(2 * torch.pi * n / NFFT)
        ang = 2 * torch.pi * torch.arange(NFFT // 2 + 1, dtype=torch.float64)[:, None] * n / NFFT
        self.stft = torch.cat([ang.cos() * win, -ang.sin() * win])[:, None].float().to(dev)  # [18, 1, 16]
        w = torch.full((NFFT // 2 + 1, 1), 2.0, dtype=torch.float64)
        w[0] = w[-1] = 1.0
        self.istft = self._overlap(torch.cat([ang.cos() * w * win / NFFT, -ang.sin() * w * win / NFFT])).to(dev)
        self.win2 = self._overlap((win * win)[None]).to(dev)
        self.harm = torch.arange(1, 10, device=dev).float()
        self._graphs: dict[tuple[int, int], tuple] = {}
        self._pool = None
        cuda.drain()

    @staticmethod
    def _tiles(w: torch.Tensor) -> torch.Tensor:
        """[out, in, K] -> [out / 32][in][K][32], the order in which the convolution kernels read them"""
        return w.unflatten(0, (-1, 32)).permute(0, 2, 3, 1).contiguous()

    @staticmethod
    def _polyphase(w: torch.Tensor, b: torch.Tensor, u: int):
        """Nearest-neighbour upsampling by u followed by a causal convolution = u interleaved short convolutions."""
        out, inp, k = w.shape
        taps = (k - 1 + u - 1) // u + 1
        p = torch.zeros(out, u, inp, taps, dtype=torch.float64, device=w.device)
        for phase in range(u):
            for j in range(k):  # tap j reads upsampled index phase - (k-1) + j
                p[:, phase, :, taps - 1 + (phase - (k - 1) + j) // u] += w[:, :, j].double()
        return p.reshape(out * u, inp, taps).float(), b.repeat_interleave(u), u, taps

    @staticmethod
    def _overlap(w: torch.Tensor) -> torch.Tensor:
        """Pieces of a signal [channels, NFFT], one every NHOP samples -> weights for `_overlap_add`"""
        return w.unflatten(1, (-1, NHOP)).flip(1).permute(2, 0, 1).contiguous().float()

    # ---- network ---------------------------------------------------------------------------------
    @staticmethod
    def _overlap_add(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        """[B, channels, n] -> [B, (n - 1) * NHOP + NFFT].  The same as a transposed convolution, which would add the
        pieces in another order, and so round differently, every time."""
        return F.conv1d(x, w, padding=w.shape[2] - 1).transpose(1, 2).flatten(1)

    def _activated(self, B: int, ch: int, L: int) -> torch.Tensor:
        """Room for an activated signal.  Convolutions read whole tiles, that is up to 8 * 12 samples past the end of a
        row."""
        n = B * ch * (PAD + L)
        return torch.empty(n + 128, device=self.device)[:n].view(B, ch, -1)

    def _conv(self, x, weights, k: int, d: int, alpha, res=None):
        """v = conv(x), or res + conv(x).  Returns (v if there is a residual, snake(v) if there is an alpha)."""
        B, ch, L = x.shape
        L -= PAD
        out = None if res is None else torch.empty(B, ch, L, device=self.device)
        y = None if alpha is None else self._activated(B, ch, L)

        def blocks(n):
            return B * ch // 32 * -(-L // (8 * n))

        # The tile size with the least work for the busiest processor.
        n = min(TILES[ch], key=lambda n: (-(-blocks(n) // self.processors) * n, -n))

        def ptr(t):
            return None if t is None else t.data_ptr()

        self.mod[f"hift_conv_{ch}_{n}"](
            self.stream,
            blocks(n),
            32 * WARPS[ch],
            _Conv(*map(ptr, (x, *weights, res, out, y, alpha)), ch, L, k, d),
            shared=512 * WARPS[ch] * n,
        )
        return out, y

    def _resblock(self, x, layers, k):
        B, ch, L = x.shape
        y = self._activated(B, ch, L)
        self.mod["hift_snake"](self.stream, B * ch * ((L + 2047) // 2048), 256, x, y, layers[0][2], ch, L, B * ch)
        for i, (d, (c1, c2, _, a2)) in enumerate(zip(DILATIONS, layers)):
            _, y = self._conv(y, c1, k, d, a2)
            x, y = self._conv(y, c2, k, 1, layers[i + 1][2] if i < 2 else None, x)
        return x

    def _pitch(self, mel):
        """[B, 80, T] zero padded -> f0 [B, T], as accurate as upstream's fp64 network"""
        B, _, T = mel.shape
        row, slack = 8 + T + 8, 32  # kernels read whole tiles of 32 frames
        x = torch.zeros(2 * B * MEL * row + slack, device=self.device)
        x[: B * MEL * row].view(B, MEL, row)[..., 8 : 8 + T] = mel
        for i, (w, b, ch, k) in enumerate(self.f0):  # the first one looks ahead, the others back
            y = torch.empty(2 * B * len(b) * row + slack, device=self.device)
            self.mod["hift_f0_conv"](
                self.stream,
                B * len(b) // 32 * -(-T // 32),
                256,
                x,
                w,
                b,
                y,
                ch,
                k,
                0 if i == 0 else 1 - k,
                T,
                B * ch,
                w[0].numel(),
                shared=32768,
            )
            x = y
        h = x[:-slack].view(2, B, -1, row)[..., 8 : 8 + T].double().sum(0)
        return F.linear(h.transpose(1, 2), *self.f0_out).squeeze(-1).abs().float()

    def _forward(self, mel, nf):
        """mel [B, 80, T] zero padded; nf [B] frame counts"""
        B, _, T = mel.shape
        end, i = nf[:, None] * HOP, torch.arange(-8, T * HOP + 8, device=self.device)[None]
        # Reflection of the source at the end of each sequence.
        tail = torch.where(i >= end, 2 * (end - 1) - i, i).abs().clamp(0, T * HOP - 1)
        # f0 -> phase-coherent harmonic source
        f0 = self._pitch(mel)  # [B, T]
        rad = (f0[..., None] * self.harm / SR) % 1
        phase = torch.cumsum(rad, 1) * 2 * np.pi * HOP
        uv = (f0 > 10).float()[..., None]
        voiced = torch.sin(phase) * 0.1 * uv  # constant within a frame
        amp = uv * 0.003 + (1 - uv) * 0.1 / 3
        noise = self.sine_noise[: T * HOP].view(1, T, HOP, 9)
        s = torch.tanh(F.linear(voiced[:, :, None] + amp[:, :, None] * noise, self.src_w, self.src_b)).view(B, T * HOP)
        s = F.conv1d(s.gather(1, tail)[:, None], self.stft, stride=NHOP)  # [B, 18, 120 T + 1]
        x = F.conv1d(F.pad(mel, (0, 4)), *self.pre)
        for i, (u, _, ch) in enumerate(UPS):
            w, b, _, taps = self.ups[i]
            if i == 0:
                x = F.pad(F.leaky_relu(x, 0.1), (taps - 1, 0))
            x = F.conv1d(x, w, b)
            x = x.view(B, ch, u, -1).transpose(2, 3).reshape(B, ch, -1)
            if i == 2:
                x = torch.cat([x[:, :, 1:2], x], 2)
            w, b = self.downs[i]
            r = (15, 3, 1)[i]
            x = x + self._resblock(
                F.conv1d(F.pad(s, (r - 1, 0)) if r > 1 else s, w, b, stride=r), self.src_res[i], SRC_KERNELS[i]
            )
            L = x.shape[2]
            parts = [self._resblock(x, self.res[i][j], kk) for j, kk in enumerate(KERNELS)]
            pad, slope = (self.ups[i + 1][3] - 1, 0.1) if i < 2 else (6, 0.01)
            y = torch.empty(B, ch, L + pad, device=self.device)
            self.mod["hift_merge"](self.stream, B * ch * ((L + 2047) // 2048), 256, *parts, y, slope, L, pad, B * ch)
            x = y
        x = F.conv1d(x, *self.post)
        mask = (torch.arange(x.shape[2], device=self.device)[None] <= nf[:, None] * 120).float()[:, None]
        mag, ph = torch.exp(x[:, :9]).clamp(max=1e2) * mask, torch.sin(x[:, 9:])
        y = self._overlap_add(torch.cat([mag * torch.cos(ph), mag * torch.sin(ph)], 1), self.istft)
        y = y / self._overlap_add(mask, self.win2).clamp_min(1e-11)
        return y[:, NFFT // 2 : NFFT // 2 + T * HOP].clamp(-0.99, 0.99)

    # ---- batching --------------------------------------------------------------------------------
    @classmethod
    def _shape(cls, frames: list[int]) -> tuple[int, int]:
        return next(b for b in cls.BATCHES if len(frames) <= b), cls.bucket(max(frames))

    @classmethod
    def fits(cls, frames: list[int]) -> bool:
        """Whether mels of these lengths can share one padded batch."""
        if not frames or min(frames) < 1 or max(frames) > cls.MAX_FRAMES or len(frames) > cls.BATCHES[-1]:
            return False
        batch, padded = cls._shape(frames)
        return batch == 1 or batch * padded <= cls.BUDGET

    @classmethod
    def batches(cls, frames: list[int]) -> list[list[int]]:
        """Divides sequences of these lengths into batches (lists of indices), long ones first."""
        order, out = sorted(range(len(frames)), key=lambda i: -frames[i]), []
        while order:
            size = next(
                b for b in reversed(cls.BATCHES) if b <= len(order) and cls.fits([frames[i] for i in order[:b]])
            )
            out.append(order[:size])
            order = order[size:]
        return out

    @classmethod
    def bucket(cls, frames: int) -> int:
        """Padded length.  Sequences that are too long for a graph all have the same one: PyTorch's allocator cannot use
        the memory of one size for the next larger one, so that eight sizes would take 6 GiB instead of 2."""
        if frames > cls.BUDGET:
            return cls.MAX_FRAMES
        q = 32 if frames <= 512 else 64 if frames <= 1024 else 128
        return (frames + q - 1) // q * q

    @torch.inference_mode()
    def __call__(self, mels: list[torch.Tensor], graph: bool = True) -> tuple[torch.Tensor, list[int]]:
        """mels: [frames, 80] on the GPU.  Returns ([B, samples] fp32 waveform, valid sample counts); asynchronous, but
        ordered: whatever the caller's current stream does next sees the result."""
        nf = [len(m) for m in mels]
        if not self.fits(nf):
            raise ValueError(f"vocoder batch exceeds its budget: {nf} frames")
        B, T = self._shape(nf)
        caller = torch.cuda.current_stream()
        self.stream.wait_stream(caller)
        with torch.cuda.stream(self.stream):
            out = self._run(mels, nf, B, T, graph)
        caller.wait_stream(self.stream)
        return out, [n * HOP for n in nf]

    def warm_up(self) -> None:
        """Captures the graphs of all batches of up to 4.  The largest come first: the others reuse their memory."""
        shapes = {(b, self.bucket(t)) for b in (1, 2, 4) for t in range(32, self.BUDGET // b + 1, 32)}
        for b, t in sorted(shapes, key=lambda s: (-s[0] * s[1], s)):
            self([torch.zeros(t, MEL, device=self.device)] * b)

    def _run(self, mels, nf, B: int, T: int, graph: bool) -> torch.Tensor:
        mel, lens = self.mel[: B * MEL * T].view(B, MEL, T), self.lens[:B]
        mel.zero_()
        for i, m in enumerate(mels):
            mel[i, :, : nf[i]] = m.T
        cuda.upload(np.array(nf + [T] * (B - len(nf))), into=lens)
        if not graph or B * T > self.BUDGET:  # rare: not worth the memory a graph would hold
            return self._forward(mel, lens)[: len(nf)]
        g = self._graphs.get((B, T))
        if g is None:
            self._forward(mel, lens)  # run once eagerly: cuDNN picks its algorithms
            self.stream.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, pool=self._pool, stream=self.stream, capture_error_mode="thread_local"):
                # Copied, so that nothing the graph owns stays alive.
                self.wave[: B * T * HOP].copy_(self._forward(mel, lens).reshape(-1))
            self._pool = self._pool or g.pool()
            self._graphs[B, T] = g
        g.replay()
        return self.wave[: B * T * HOP].view(B, -1)[: len(nf)].clone()
