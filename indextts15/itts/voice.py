"""Reference recordings -> what the language model and the vocoder have to know about the voice.

The networks are upstream's: a conformer with a perceiver on top gives the 32 vectors in front of the text, an
ECAPA-TDNN the vector for the vocoder.  Several references are fused as upstream does it, by averaging both.

They are small but have more than 500 operations.  Submitting these one by one takes the CPU several times as long as
the GPU needs for them, so a launch of kernels/voice.cu does a matrix product together with everything around it.
(PyTorch would also let cuFFT and cuDNN plan every new length of a recording, on streams of their own, see cuda.Graph.)
"""

from __future__ import annotations

import functools
import math
from collections import OrderedDict
from fractions import Fraction

import torch
import torch.nn.functional as F
import torchaudio

from . import cuda

RATE, FFT, HOP, MELS = 24000, 1024, 256, 100
CONDITIONS = 32  # vectors in front of the text
D, FF, OUT = 512, 2048, 1280  # widths of the conformer, of its feed-forward layers, and of what the perceiver makes
ROWS, COLUMNS, DEPTH, TABLED = 64, 128, 32, 640  # as in voice.cu
# Its kernels, except the matrix products: members of the structure that they get, threads of a block
KERNELS = {
    "mel": ("6Qi", 128),
    "attend": ("5Q5i", 128),
    "normalize": ("4Qi", 128),
    "convolve": ("4Qi", 128),
    "lengths": ("3Qi", 256),
    "average": ("4Q2i", 256),
    "statistics": ("4Q2i", 256),
    "attentive": ("4Q2i", 256),
    "dense_plain": ("4Q2i", 256),
    "dense_relu": ("4Q2i", 256),
    "dense_sigmoid": ("4Q2i", 256),
    "excite": ("4Q4i", 128),
}


def _up(n: int, to: int) -> int:
    return -(-n // to) * to


def _at(x: torch.Tensor, column: int = 0) -> int:
    """Address of a column of x [rows, columns] in fp32"""
    return x.data_ptr() + 4 * column


def _empty(*shape: int) -> torch.Tensor:
    return torch.empty(shape, device="cuda", dtype=torch.float32)


@functools.lru_cache(4096)
def _parts(tiles: int, chunks: int) -> int:
    """Into how many parts to divide the inputs of a matrix product, so that it is done early.  In clocks of an SM: a
    block starts, computes its chunks of 32 inputs, and the last one of a tile adds up the parts"""

    def cost(parts):
        rounds = math.ceil(tiles * parts / cuda.SMS)
        return rounds * (5000 + 4450 * math.ceil(chunks / parts)) + (4000 + 1340 * parts if parts > 1 else 0)

    return min(range(1, min(16, chunks, max(1, 2 * cuda.SMS // tiles)) + 1), key=cost)


class _Matrix:
    """A matrix product as voice.cu computes it"""

    def __init__(
        self,
        kernel: cuda.Kernel,
        scratch: tuple[torch.Tensor, torch.Tensor],
        w: torch.Tensor,
        b: torch.Tensor | None = None,
        *,
        norm: tuple[torch.Tensor, torch.Tensor] | None = None,
        scale: torch.Tensor | None = None,
        shift: torch.Tensor | None = None,
        gate: bool = False,
        channels: int = 0,
        taps: int = 0,
        dilation: int = 0,
        skip: int = 0,
    ):
        """w [outputs, inputs].  norm: gain and bias of a layer norm in front of it.  scale, shift: what follows a relu.
        gate: the second half of the outputs are gates for the first.  The others as in struct Product"""
        w = w.double()
        c = torch.zeros(len(w), 4, device="cuda", dtype=torch.float64)
        if b is not None:
            c[:, 1] = b
        if norm is not None:
            gain, bias = (v.double() for v in norm)
            c[:, 0], c[:, 1] = w @ gain, c[:, 1] + w @ bias
            w = w * gain
        if scale is not None:
            c[:, 2], c[:, 3] = scale, shift
        if gate:
            half = len(w) // 2
            both = [F.pad(v.view(2, half, -1), (0, 0, 0, _up(half, 64) - half)) for v in (w, c)]
            w, c = (v.view(2, -1, 64, v.shape[-1]).transpose(0, 1).flatten(0, 2) for v in both)
        self.outputs, self.inputs = w.shape
        fill = _up(self.outputs, COLUMNS) - self.outputs
        self.w = F.pad(w.T, (0, fill, 0, _up(self.inputs, DEPTH) - self.inputs)).float().contiguous()
        self.c = F.pad(c, (0, 0, 0, fill)).float()
        self.scratch, self.across, self.chunks = scratch, len(self.c) // COLUMNS, len(self.w) // DEPTH
        self.call, self.how = cuda.Call(kernel, "8Q10i", 128), (channels, taps, dilation, skip)
        self.at = _at(self.w), _at(self.c), *(v.data_ptr() for v in scratch)

    def __call__(
        self, stream: int, rows: int, x: int, x_stride: int, y: int, y_stride: int, more: int = 0, table: int = 0
    ) -> None:
        """x, y, more, table: addresses"""
        tiles, (w, c, part, arrived) = -(-rows // ROWS) * self.across, self.at
        n, sizes = _parts(tiles, self.chunks), (rows, self.inputs, self.outputs, x_stride, y_stride)
        self.call(stream, tiles * n, x, more, w, c, table, y, part, arrived, *sizes, n, *self.how)


class VoiceEncoder:
    def __init__(self, gpt: dict[str, torch.Tensor], vocoder: dict[str, torch.Tensor]):
        """The weights of the checkpoints gpt.pth and bigvgan_generator.pth"""
        self.module = cuda.Module("voice.cu", registers=232)
        self.kernels = {name: cuda.Call(self.module[name], *how) for name, how in KERNELS.items()}
        blocks = 2 * cuda.SMS
        self.scratch = _empty(blocks, ROWS * COLUMNS + ROWS * 2), torch.zeros(blocks, device="cuda", dtype=torch.int32)
        self._prepare_conditioning({k: v.to("cuda", torch.float32) for k, v in gpt.items() if "_encoder." in k})
        name = "speaker_encoder."
        self._prepare_speaker(
            {k.removeprefix(name): v.to("cuda", torch.float32) for k, v in vocoder.items() if k.startswith(name)}
        )
        turns = torch.arange(FFT, device="cuda", dtype=torch.float64) * 2 * math.pi / FFT
        self.turn = torch.stack([turns.cos(), -turns.sin()], 1).float()
        self.window = torch.hann_window(FFT, device="cuda", dtype=torch.float32)
        bank = torchaudio.functional.melscale_fbanks(FFT // 2 + 1, 0.0, RATE / 2, MELS, RATE)  # [513, 100]
        low = (bank != 0).int().argmax(0)
        assert all((bank[i + 32 :, j] == 0).all() for j, i in enumerate(low))
        self.bank = torch.stack([F.pad(bank, (0, 0, 0, 32))[i : i + 32, j] for j, i in enumerate(low)]).cuda()
        self.low = low.int().cuda()  # the first frequency in each of the 100
        self.resamplers: OrderedDict[int, tuple] = OrderedDict()
        for rate in (16000, 22050, 32000, 44100, 48000):  # so that nobody has to wait for the filters of these
            self.resample(torch.zeros(FFT, device="cuda"), rate)
        cuda.drain()

    def _matrix(self, kernel: str, *weights, **settings) -> _Matrix:
        return _Matrix(self.module[kernel], self.scratch, *weights, **settings)

    # ---- sound -> logarithms of a mel spectrum, [frames, 100]
    def resample(self, x: torch.Tensor, rate: int) -> torch.Tensor:
        """What torchaudio.transforms.Resample does, x [samples] on the GPU"""
        if rate == RATE:
            return x
        have = self.resamplers.get(rate)
        if have is None:
            ratio = Fraction(rate, RATE)
            if ratio.numerator * ratio.denominator > 1 << 22:  # 12345.6 Hz: the filters would need gigabytes
                ratio = ratio.limit_denominator(1000)
            old, new = ratio.numerator, ratio.denominator
            t = torchaudio.transforms.Resample(old, new)
            have = self.resamplers[rate] = (old, new, t.kernel[:, 0].T.contiguous().to("cuda", torch.float32), t.width)
            if len(self.resamplers) > 16:
                self.resamplers.popitem(last=False)
        old, new, kernel, width = have
        y = F.pad(x, (width, width + old)).unfold(0, len(kernel), old) @ kernel
        # As many samples as torchaudio leaves, which computes that in fp32.  With the rate itself, not with the ratio
        # that may stand for it: otherwise a recording could turn out to be longer than audio.LONGEST
        return y.reshape(-1)[: int(torch.tensor(RATE * len(x) / rate).ceil())]

    def mel(self, sound: torch.Tensor, rate: int) -> torch.Tensor:
        """sound [channels, samples]"""
        x = sound.to("cuda", torch.float32, non_blocking=True)
        x = self.resample(x.mean(0) if len(x) > 1 else x[0], rate).contiguous()
        if not FFT <= len(x) < (2 * len(self.places) + 2) * HOP:  # the kernels would read what is not there
            raise ValueError(f"cannot analyse {len(x)} samples")
        y, stream = _empty(len(x) // HOP + 1, MELS), torch.cuda.current_stream().cuda_stream
        tables = (_at(self.window), _at(self.turn), _at(self.bank), _at(self.low))
        self.kernels["mel"](stream, len(y), _at(x), *tables, _at(y), len(x))
        return y

    # ---- conformer and perceiver: mel -> [32, 1280]
    def _prepare_conditioning(self, g: dict[str, torch.Tensor]) -> None:
        c = {k.removeprefix("conditioning_encoder."): v for k, v in g.items() if k.startswith("conditioning_encoder.")}
        p = {k.removeprefix("perceiver_encoder."): v for k, v in g.items() if k.startswith("perceiver_encoder.")}
        both = lambda name: (c[name + ".weight"], c[name + ".bias"])  # noqa: E731
        scale = math.sqrt(D)
        # Every frame goes in as 49 frequencies x 512 channels
        w = c["embed.out.0.weight"].view(D, D, 49).transpose(1, 2).flatten(1)
        self.embed = self._matrix("embed", w * scale, c["embed.out.0.bias"] * scale)
        self.stem = torch.cat([c["embed.conv.0.weight"].flatten(1).T, c["embed.conv.0.bias"][None]])  # [10, 512]
        self.layers, self.places = [], c["embed.pos_enc.pe"][0]
        for i in range(6):
            n = f"encoders.{i}."
            a, m = n + "self_attn.", n + "conv_module."
            u, v = (c[f"{a}pos_bias_{j}"].flatten() for j in "uv")  # [512]
            heads = lambda x: x.unflatten(0, (8, 64)).sum(1)  # noqa: E731
            # score = (q + u) k + (q + v) r = q (k + r) + (u k + v r), with the positions r: the outputs are k and u k,
            # both of which get their share of r from a table, then q and the values
            k, key = both(a + "linear_k")
            (q, query), (x, value) = both(a + "linear_q"), both(a + "linear_v")
            w = torch.cat([k, heads(k * u[:, None]), k.new_zeros(TABLED - D - 8, D), q, x])
            b = torch.cat([key, heads(key * u), k.new_zeros(TABLED - D - 8), query, value])
            depth = torch.stack([*both(m + "norm"), c[m + "depthwise_conv.bias"], torch.zeros(D, device="cuda")], 1)
            last = torch.stack([*both(n + "norm_final"), *torch.zeros(2, D, device="cuda")], 1)
            self.layers.append(
                dict(
                    query=self._matrix("query", w, b, norm=both(n + "norm_mha")),
                    out=self._matrix("add", *both(a + "linear_out")),
                    gate=self._matrix(
                        "gate",
                        c[m + "pointwise_conv1.weight"][..., 0],
                        c[m + "pointwise_conv1.bias"],
                        norm=both(n + "norm_conv"),
                        gate=True,
                    ),
                    taps=c[m + "depthwise_conv.weight"][:, 0].T.contiguous(),  # [15, 512]
                    depth=depth,
                    narrow=self._matrix("add", c[m + "pointwise_conv2.weight"][..., 0], c[m + "pointwise_conv2.bias"]),
                    widen=self._matrix("widen", *both(n + "feed_forward.w_1"), norm=both(n + "norm_ff")),
                    back=self._matrix("add", *both(n + "feed_forward.w_2")),
                    last=last,
                    positions=(c[a + "linear_pos.weight"], v),
                )
            )
        self.tables = self._tables(1024)
        self.project = self._matrix(
            "project", p["proj_context.weight"], p["proj_context.bias"], norm=both("after_norm")
        )
        self.latents, self.gain = p["latents"], p["norm.gamma"] * math.sqrt(OUT)
        self.gain = self.gain.expand(OUT).contiguous()
        self.none = torch.zeros(8, device="cuda")
        self.reading = [
            dict(
                q=self._matrix("plain", p[n + "0.to_q.weight"]),
                kv=self._matrix("plain", p[n + "0.to_kv.weight"]),
                out=self._matrix("add", p[n + "0.to_out.weight"]),
                widen=self._matrix("gated", p[n + "1.0.weight"], p[n + "1.0.bias"], gate=True),
                back=self._matrix("add", p[n + "1.2.weight"], p[n + "1.2.bias"]),
            )
            for n in ("layers.0.", "layers.1.")
        ]

    def _tables(self, frames: int) -> list[torch.Tensor]:
        """For every layer [frames, 640]: the positions as part of the keys, and as part of the scores of each head"""
        out = []
        for w, v in (layer["positions"] for layer in self.layers):
            r = self.places[:frames] @ w.T
            out.append(F.pad(torch.cat([r, (r * v).unflatten(1, (8, 64)).sum(-1)], 1), (0, TABLED - D - 8)))
        return out

    def conditioning(self, mel: torch.Tensor) -> torch.Tensor:
        """mel [frames, 100]"""
        T, stream, kernel = (len(mel) - 1) // 2, torch.cuda.current_stream().cuda_stream, self.kernels
        attend, blocks = kernel["attend"], -(-T // 8)
        x, y, wide, q = _empty(T, D), _empty(T, D), _empty(T, FF), _empty(T, TABLED + 2 * D)
        X, Y, Z, Q, row = _at(x), _at(y), _at(wide), _at(q), q.shape[1]
        self.embed(stream, T, _at(mel), MELS, X, D, more=_at(self.stem))
        tables = self.tables if T <= len(self.tables[0]) else self._tables(T)
        for layer, table in zip(self.layers, tables):
            layer["query"](stream, T, X, D, Q, row, table=_at(table))
            keys, values, query, score = Q, _at(q, TABLED + D), _at(q, TABLED), _at(q, D)
            attend(stream, -(-T // 32) * 8, query, keys, values, score, Y, T, T, row, row, row)
            layer["out"](stream, T, Y, D, X, D)
            layer["gate"](stream, T, X, D, Y, D)
            kernel["convolve"](stream, blocks, Y, _at(layer["taps"]), _at(layer["depth"]), Z, T)
            layer["narrow"](stream, T, Z, D, X, D)
            layer["widen"](stream, T, X, D, Z, FF)
            layer["back"](stream, T, Z, FF, X, D)
            kernel["normalize"](stream, blocks, X, 0, _at(layer["last"]), X, T)
        z = _empty(CONDITIONS + T, OUT)  # the vectors, and behind them what they are made from
        z[:CONDITIONS] = self.latents
        Z = _at(z)
        self.project(stream, T, X, D, _at(z, CONDITIONS * OUT), OUT)
        width = self.reading[0]["widen"].outputs // 2
        kv, few = _empty(CONDITIONS + T, 2 * D), _empty(CONDITIONS, width)
        K, V, Y, E = _at(kv), _at(kv, D), _at(few), _at(few, CONDITIONS * D)
        for layer in self.reading:
            layer["q"](stream, CONDITIONS, Z, OUT, Y, D)
            layer["kv"](stream, CONDITIONS + T, Z, OUT, K, 2 * D)
            attend(stream, 8, Y, K, V, _at(self.none), E, CONDITIONS, CONDITIONS + T, D, 2 * D, 0)
            layer["out"](stream, CONDITIONS, E, D, Z, OUT)
            layer["widen"](stream, CONDITIONS, Z, OUT, Y, width)
            layer["back"](stream, CONDITIONS, Y, width, Z, OUT)
        out = _empty(CONDITIONS, OUT)
        kernel["lengths"](stream, CONDITIONS, Z, _at(self.gain), _at(out), OUT)
        return out

    # ---- speaker encoder: mel -> [512]
    def _prepare_speaker(self, s: dict[str, torch.Tensor]) -> None:
        def after(name):  # a batch norm is y = x * scale + shift
            n = name + ".norm.norm." if name + ".norm.norm.weight" in s else name + ".norm."
            scale = s[n + "weight"] / torch.sqrt(s[n + "running_var"] + 1e-5)
            return dict(scale=scale, shift=s[n + "bias"] - s[n + "running_mean"] * scale)

        def taps(name):  # weights [outputs, taps * channels] and bias
            n = name + ".conv.conv." if name + ".conv.conv.weight" in s else name + ".conv."
            return s[n + "weight"].transpose(1, 2).flatten(1), s[n + "bias"]

        def layer(kernel, name, **settings):
            return self._matrix(kernel, *taps(name), **after(name), **settings)

        self.first = layer("tdnn_taps", "blocks.0", channels=MELS, taps=5, dilation=1)
        self.blocks = []
        for i in (1, 2, 3):
            n = f"blocks.{i}."
            spread = dict(channels=64, taps=3, dilation=i + 1)
            (w1, b1), (w2, b2) = taps(n + "se_block.conv1"), taps(n + "se_block.conv2")
            self.blocks.append(
                dict(
                    into=layer("tdnn", n + "tdnn1", skip=448),
                    chain=[
                        layer("tdnn_more" if k else "tdnn_taps", f"{n}res2net_block.blocks.{k}", **spread)
                        for k in range(7)
                    ],
                    out=layer("tdnn", n + "tdnn2"),
                    gate=(w1.contiguous(), b1, w2.contiguous(), b2),
                )
            )
        self.join = layer("tdnn", "mfa")
        w, b = taps("asp.tdnn")  # inputs: the frame, mean and deviation of all frames
        self.focus = self._matrix("tdnn_tanh", w[:, :1536], b, **after("asp.tdnn"))
        self.whole = w[:, 1536:].contiguous(), b
        self.score = self._matrix("plain", *taps("asp.conv"))
        norm, (w, b) = after("asp_bn"), taps("fc")
        self.last = (w * norm["scale"]).contiguous(), b + w @ norm["shift"]

    def speaker(self, mel: torch.Tensor) -> torch.Tensor:
        """mel [frames, 100]"""
        T, stream, kernel = len(mel), torch.cuda.current_stream().cuda_stream, self.kernels
        rest, u, y = _empty(T, D), _empty(T, 448 + D), _empty(T, D)
        x, few, h, mean = _empty(T, 3 * D), _empty(T, 128), _empty(T, 3 * D), _empty(6 * D)
        U, Y, H, M, row, wide = _at(u), _at(y), _at(h), _at(mean), u.shape[1], 3 * D
        self.first(stream, T, _at(mel), MELS, _at(rest), D)
        before, stride = _at(rest), D
        for i, block in enumerate(self.blocks):
            # Columns of u: the first 64 channels, then what is made of the others, and behind that the others
            block["into"](stream, T, before, stride, U, row)
            for k, step in enumerate(block["chain"]):
                step(stream, T, _at(u, D + 64 * k), row, _at(u, 64 * k + 64), row, more=_at(u, 64 * k) if k else 0)
            block["out"](stream, T, U, row, Y, D)
            kernel["average"](stream, D // 32, Y, 0, M, 0, T, D)
            now, (w1, b1, w2, b2) = _at(x, i * D), map(_at, block["gate"])
            hidden, gate = _at(mean, D), _at(mean, 2 * D)
            kernel["dense_relu"](stream, 128 // 8, M, w1, b1, hidden, D, 1)
            kernel["dense_sigmoid"](stream, D // 8, hidden, w2, b2, gate, 128, 1)
            kernel["excite"](stream, -(-T // 8), Y, before, gate, now, T, D, stride, wide)
            before, stride = now, wide
        self.join(stream, T, _at(x), wide, H, wide)
        kernel["statistics"](stream, wide // 32, H, 0, M, _at(mean, wide), T, wide)
        kernel["dense_plain"](stream, 128 // 8, M, *map(_at, self.whole), _at(self.focus.c, 1), 2 * wide, 4)
        self.focus(stream, T, H, wide, _at(few), 128)
        self.score(stream, T, _at(few), 128, _at(x), wide)
        kernel["attentive"](stream, wide // 32, H, _at(x), M, _at(mean, wide), T, wide)
        out = _empty(D)
        kernel["dense_plain"](stream, D // 8, M, *map(_at, self.last), _at(out), 2 * wide, 1)
        return out

    def __call__(self, sound: torch.Tensor, rate: int) -> tuple[torch.Tensor, torch.Tensor]:
        """sound [channels, samples] -> (conditioning [32, 1280], speaker [512])"""
        mel = self.mel(sound, rate)
        return self.conditioning(mel), self.speaker(mel)


def fuse(vectors: list[torch.Tensor]) -> torch.Tensor:
    return torch.stack(vectors).sum(0) / len(vectors)
