"""Voice prompt features: reference audio -> speech tokens, mel spectrogram and speaker embedding.

Upstream computes these with whisper's and Matcha's mel code, torchaudio's kaldi fbank and two ONNX models, the speaker
model on one CPU thread.  Here everything runs on the GPU in fp32 (the mel spectrogram that conditions the flow model in
fp64).  The two networks are ports of the ONNX graphs and take their weights straight from the .onnx files, so no second
inference runtime is needed.  They run as CUDA graphs over a few input lengths; everything past the end of the audio is
held at zero, which is exactly what the convolutions of the original networks see there.
"""

from __future__ import annotations

import contextlib
import functools
import io
import math
import signal
import struct
import subprocess
import sys
import threading
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F

from .cuda import drain, flush, page_locked, upload

MAX_SECONDS, MIN_TOKENS = 30, 5  # upstream refuses longer prompts; shorter ones carry no voice
MAX_VALUES = 1 << 24  # of all channels together; 30 s are 11.5 million at 192 kHz in stereo or at 48 kHz in 8 channels
FROM_OUTSIDE = signal.SIGKILL, signal.SIGTERM, signal.SIGINT, signal.SIGHUP  # Linux kills when there is no memory left


class PromptError(ValueError):
    """The reference audio cannot be used (a client error)."""


class Prompt:
    """Voice features on the GPU: `tokens_gpu` [n] (speech tokens, 25 per second), `mel` [2 n, 80], `speaker` [192].

    They may still be in the making, but whatever follows on the same stream sees them complete.  `loudness` is the
    level of the louder parts of the recording in dB."""

    def __init__(
        self,
        tokens: torch.Tensor,
        mel: torch.Tensor,
        speaker: torch.Tensor,
        host: torch.Tensor,
        sent: torch.cuda.Event,
        loudness: float,
    ):
        self.tokens_gpu, self.mel, self.speaker, self.loudness = tokens, mel, speaker, loudness
        self._staged, self._sent = host, sent

    def __len__(self) -> int:
        return len(self.tokens_gpu)

    def arrived(self) -> bool:
        """Whether the speech tokens have reached the host."""
        return self._sent.query()

    @functools.cached_property
    def tokens(self) -> np.ndarray:
        """The speech tokens on the host.  The first access waits for them and frees pinned memory, which only the
        thread that submits work to the stream may do (see Engine._finish_loop)."""
        self._sent.synchronize()
        tokens, self._staged = self._staged.numpy().copy(), None
        return tokens


# ---- audio ---------------------------------------------------------------------------------------
def _too_many(rate: int, channels: int) -> int:
    """Samples per channel at which decoding stops, because the recording is too long anyway.  A file of a megabyte can
    contain hours of silence."""
    return min((MAX_SECONDS + 1) * rate, MAX_VALUES // channels)


def decode_audio(data: bytes) -> tuple[np.ndarray, int]:
    """Any common container/codec -> (mono fp32 samples in [-1, 1], sample rate)."""
    x, rate = _with_libsndfile(data) or _with_ffmpeg(data)
    if len(x) >= _too_many(rate, x.shape[1]):
        raise PromptError(
            f"reference audio is too long, the limit is {MAX_SECONDS} s and {MAX_VALUES} samples of all channels"
        )
    x = x.mean(axis=1)
    peak = np.abs(x).max(initial=0)
    if not (np.isfinite(peak) and peak < 1e6 and 4000 <= rate <= 768000):
        raise PromptError("reference audio is corrupt")
    if peak == 0:
        raise PromptError("reference audio is empty or silent")
    return x, int(rate)


def _with_libsndfile(data: bytes) -> tuple[np.ndarray, int] | None:
    """What upstream uses.  None if it does not know the format or may be wrong about the length: that of an MP3 file is
    a guess unless the file states it, and a WAV file can state 0, if whoever wrote it could not go back."""
    with contextlib.suppress(Exception), sf.SoundFile(io.BytesIO(data)) as f:
        if f.frames and f.format != "MP3":
            return f.read(_too_many(f.samplerate, f.channels), dtype="float32", always_2d=True), f.samplerate
    return None


class _FFmpeg:
    """FFmpeg's libraries, in one process per recording (see decode.py).  Because it takes 0.1 s to start one, the next
    is always there already."""

    SECONDS = 10  # an ordinary recording takes 0.1 s, an unusual one up to a second or two

    def __init__(self):
        self._next: subprocess.Popen | None = None
        self._lock = threading.Lock()

    def _start(self) -> subprocess.Popen:
        limits = MAX_SECONDS + 1, MAX_VALUES, 2 * self.SECONDS
        return subprocess.Popen(
            [sys.executable, "-P", str(Path(__file__).with_name("decode.py")), *map(str, limits)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            start_new_session=True,  # Ctrl+C is for the service, which still answers the open requests
        )

    def __call__(self, data: bytes) -> tuple[np.ndarray, int]:
        with self._lock:
            process, self._next = self._next, self._start()
        if process is None or process.poll() is not None:  # the first call, or something killed it
            process = self._start()
        with process:
            try:
                samples, message = process.communicate(data, self.SECONDS)
            except subprocess.TimeoutExpired:
                process.kill()
                raise PromptError("cannot decode reference audio: it takes too long") from None
        if -process.returncode in FROM_OUTSIDE:
            raise RuntimeError("the decoder of the reference audio was killed")
        if process.returncode:
            reason = message.decode(errors="replace").strip() or f"the decoder failed ({process.returncode})"
            raise PromptError(f"cannot decode reference audio: {reason}")
        if not samples:
            raise PromptError("reference audio is empty")
        rate, channels = struct.unpack_from("<II", samples)
        return np.frombuffer(samples, np.float32, offset=8).reshape(-1, channels), rate


_with_ffmpeg = _FFmpeg()


def levels(x: np.ndarray, rate: int) -> tuple[float, float]:
    """Level in dB of the quieter and of the louder parts: a tenth of all 20 ms windows is below the first, a tenth
    above the second."""
    n = rate // 50
    if len(x) < n:
        return -120.0, -120.0
    power = np.square(x[: len(x) // n * n].reshape(-1, n), dtype=np.float32).mean(1)
    quiet, loud = 10 * np.log10(np.quantile(power, (0.1, 0.9)) + 1e-12)
    return float(quiet), float(loud)


def _reduced(orig: int, new: int) -> tuple[int, int, float]:
    g = math.gcd(orig, new)
    return orig // g, new // g, min(orig, new) // g * 0.99  # 0.99: roll-off, in units of the common period


@functools.lru_cache(maxsize=32)
def _filter_bank(orig: int, new: int, device: torch.device) -> tuple[torch.Tensor, int]:
    o, n, base = _reduced(orig, new)
    width = math.ceil(6 * o / base)
    t = (
        torch.arange(0, -n, -1)[:, None, None] / n
        + torch.arange(-width, width + o, dtype=torch.float64)[None, None] / o
    )
    t = (t * base).clamp(-6, 6)
    window = torch.cos(t * math.pi / 6 / 2) ** 2
    t = t * math.pi
    return (torch.where(t == 0, 1.0, t.sin() / t) * window * (base / o)).float().to(device), width


def resample(x: torch.Tensor, orig: int, new: int) -> torch.Tensor:
    """torchaudio.transforms.Resample(orig, new) with its default settings (windowed sinc, width 6, rolloff 0.99); x:
    [n]."""
    if orig == new:
        return x
    o, n, base = _reduced(orig, new)
    size = int(torch.ceil(torch.as_tensor(n * len(x) / o)))
    if o * n <= 1 << 21:
        bank, width = _filter_bank(orig, new, x.device)
        # In blocks of constant size: cuDNN needs up to 1 ms to plan a convolution for a new one, and keeps all plans.
        block = (1 << 17) // o * o
        parts = F.pad(x, (width, width + block - len(x) % block)).unfold(0, block + 2 * width, block)
        return torch.cat([F.conv1d(p[None, None], bank, stride=o)[0] for p in parts], 1).T.reshape(-1)[:size]
    # Rates without a common factor (say 44101 Hz) would need a bank of many gigabytes: evaluate the few non-zero taps
    # instead, in parts of constant size.
    reach = 6 * o / base
    taps, out = torch.arange(int(2 * reach) + 1, device=x.device), []
    step = (1 << 22) // len(taps)
    for k in range(0, size, step):
        at = torch.arange(k, min(k + step, size), dtype=torch.float64, device=x.device) * o / n
        i = torch.ceil(at - reach).long()[:, None] + taps
        t = (i - at[:, None]) * base / o
        w = torch.sinc(t) * torch.cos(t.clamp(-6, 6) * math.pi / 12) ** 2 * (base / o)
        out.append((x[i.clamp(0, len(x) - 1)] * ((i >= 0) & (i < len(x))) * w).sum(1).float())
    return torch.cat(out)


def mel_filters(rate: int, n_fft: int, n_mels: int) -> np.ndarray:
    """librosa.filters.mel(sr=rate, n_fft=n_fft, n_mels=n_mels): Slaney scale and normalisation, 0 .. rate/2."""

    def hz(m):
        return np.where(m >= 15.0, 1000.0 * np.exp(np.log(6.4) / 27.0 * (m - 15.0)), 200.0 / 3 * m)

    top = 15.0 + np.log(rate / 2 / 1000.0) / (np.log(6.4) / 27.0)
    f, bins = hz(np.linspace(0.0, top, n_mels + 2)), np.fft.rfftfreq(n_fft, 1.0 / rate)
    ramps, width = np.subtract.outer(f, bins), np.diff(f)[:, None]
    w = np.maximum(0, np.minimum(-ramps[:-2] / width[:-1], ramps[2:] / width[1:])).astype(np.float32)
    return w * (2.0 / (f[2:] - f[:-2]))[:, None]


class Spectra:
    ROWS = 512  # per call of cuFFT

    def __init__(self, device):
        def f32(a):
            return torch.as_tensor(a, dtype=torch.float32).to(device)

        self.filters_tts, self.filters_asr = f32(mel_filters(24000, 1920, 80)), f32(mel_filters(16000, 400, 128))
        self.hann_tts, self.hann_asr = f32(torch.hann_window(1920)), f32(torch.hann_window(400))
        self.povey = f32(torch.hann_window(400, periodic=False).pow(0.85))

        def mel(f):
            return 1127.0 * np.log(1.0 + f / 700.0)

        low, step = mel(20.0), (mel(8000.0) - mel(20.0)) / 81
        left, bins = (
            low + torch.arange(80)[:, None] * step,
            1127.0 * (1.0 + 31.25 * torch.arange(256) / 700.0).log()[None],
        )
        tri = torch.minimum(
            (bins - left) / ((left + step) - left), ((left + 2 * step) - bins) / ((left + 2 * step) - (left + step))
        )
        self.filters_kaldi = f32(F.pad(tri.clamp(min=0), (0, 1)))

    @classmethod
    def _rfft(cls, x: torch.Tensor, n: int) -> torch.Tensor:
        """Spectrum of every row, in blocks of constant size: another number of rows would need another plan, and to
        make one keeps the CPU busy for 3 ms."""
        blocks = F.pad(x, (0, 0, 0, -len(x) % cls.ROWS)).split(cls.ROWS)
        return torch.cat([torch.fft.rfft(b, n) for b in blocks])[: len(x)]

    def tts_mel(self, x: torch.Tensor) -> torch.Tensor:
        """Matcha mel_spectrogram (n_fft 1920, hop 480, centre off); x: [n] at 24 kHz -> [frames, 80]

        In near-silent bands an fp32 FFT leaves errors above 1e-3 in the logarithm (upstream has them too), hence fp64.
        """
        y = F.pad(x[None, None], (720, 720), mode="reflect")[0, 0].double()
        s = self._rfft(y.unfold(0, 1920, 480) * self.hann_tts.double(), 1920).T
        return (
            (self.filters_tts.double() @ torch.view_as_real(s).square().sum(-1).add(1e-9).sqrt())
            .clamp(min=1e-5)
            .log()
            .T.float()
        )

    def asr_mel(self, x: torch.Tensor) -> torch.Tensor:
        """whisper.log_mel_spectrogram(n_mels=128); x: [n] at 16 kHz -> [128, frames]"""
        y = F.pad(x[None, None], (200, 200), mode="reflect")[0, 0]
        s = self._rfft(y.unfold(0, 400, 160)[:-1] * self.hann_asr, 400).T
        m = (self.filters_asr @ s.abs().square()).clamp(min=1e-10).log10()
        return (torch.maximum(m, m.max() - 8.0) + 4.0) / 4.0

    def fbank(self, x: torch.Tensor) -> torch.Tensor:
        """torchaudio.compliance.kaldi.fbank(num_mel_bins=80, dither=0), mean-normalised; x: [n] at 16 kHz -> [frames,
        80]"""
        w = x.unfold(0, 400, 160)
        w = w - w.mean(1, keepdim=True)
        w = (w - 0.97 * torch.cat([w[:, :1], w[:, :-1]], 1)) * self.povey
        m = (self._rfft(w, 512).abs().square() @ self.filters_kaldi.T).clamp(min=torch.finfo(torch.float32).eps).log()
        return m - m.mean(0, keepdim=True)


# ---- networks ------------------------------------------------------------------------------------
def _parameters(path: str) -> tuple[list, dict]:
    """(op type, weights) of every node with weights, in execution order, and all tensor constants."""
    import onnx
    from onnx import numpy_helper

    g = onnx.load(path).graph
    init = {i.name: i for i in g.initializer}
    const = {n.output[0]: numpy_helper.to_array(n.attribute[0].t) for n in g.node if n.op_type == "Constant"}

    def get(name):
        return torch.from_numpy(numpy_helper.to_array(init[name]).copy())

    return [
        (n.op_type, [get(i) for i in n.input if i in init]) for n in g.node if any(i in init for i in n.input)
    ], const


class _Bucketed:
    """Runs `_network(x, n)` as a CUDA graph for inputs padded to a multiple of `STEP` output frames; n is the valid
    length."""

    STEP: int
    LIMIT: int  # buckets

    def _setup(self, device, stream):
        self.device, self.stream, self._graphs, self._pool = torch.device(device), stream, {}, None

    def _run(self, x: torch.Tensor, frames: int, bucket: int) -> torch.Tensor:
        """x: [channels, frames]; the result is only valid until the next call."""
        entry = self._graphs.get(bucket)
        if entry is None:
            xb = torch.zeros(x.shape[0], bucket * self.STEP * self.RATIO, device=self.device)
            nb = torch.ones((), device=self.device)
            self._network(xb, nb)  # lets cuDNN pick its algorithms outside the capture
            self.stream.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, pool=self._pool, stream=self.stream, capture_error_mode="thread_local"):
                out = self._network(xb, nb)
            self._pool = self._pool or g.pool()
            entry = self._graphs[bucket] = g, xb, nb, out
        g, xb, nb, out = entry
        xb.zero_()
        xb[:, :frames] = x
        nb.fill_(float(frames))
        g.replay()
        return out

    def warm_up(self) -> None:
        with torch.cuda.stream(self.stream):
            for b in range(1, self.LIMIT + 1):
                self._run(torch.zeros(self.CHANNELS, 8, device=self.device), 8, b)


def _valid(length: torch.Tensor, size: int) -> torch.Tensor:
    return (torch.arange(size, device=length.device) < length).float()


class SpeechTokenizer(_Bucketed):
    """speech_tokenizer_v3: whisper-style encoder (12 layers, rotary attention plus a depthwise 'memory' convolution)
    and FSQ."""

    WIDTH, HEADS, LAYERS, CHANNELS = 1280, 20, 12, 128
    STEP, RATIO, LIMIT = 64, 4, 12  # 64 tokens = 256 mel frames; 768 tokens cover 30 s

    def __init__(self, path: str, device, stream):
        self._setup(device, stream)
        nodes, const = _parameters(path)

        def dev(t):
            return t.to(device, torch.float32)

        conv, rest = nodes[:2], iter(nodes[2:])
        self.stem = [tuple(dev(w) for w in ws) for _, ws in conv]

        def take(op, *shapes):
            kind, w = next(rest)
            if kind != op or [tuple(t.shape) for t in w] != list(shapes):
                raise ValueError(
                    f"unexpected speech tokenizer graph: {kind} {[tuple(t.shape) for t in w]}, wanted {op} {shapes}"
                )
            return dev(w[0])

        d = self.WIDTH
        vec, mat = lambda op, n=d: take(op, (n,)), lambda a=d, b=d: take("MatMul", (a, b)).T.contiguous()
        self.layers = []
        for _ in range(self.LAYERS):
            n1 = vec("Mul"), vec("Add")
            q, qb, k, v, vb = mat(), vec("Add"), mat(), mat(), vec("Add")
            memory = take("Conv", (d, 1, 31))
            o, ob, n2 = mat(), vec("Add"), (vec("Mul"), vec("Add"))
            self.layers.append(
                (
                    n1,
                    (torch.cat([q, k, v]), torch.cat([qb, torch.zeros_like(qb), vb])),
                    memory,
                    (o, ob),
                    n2,
                    (mat(d, 4 * d), vec("Add", 4 * d)),
                    (mat(4 * d, d), vec("Add")),
                )
            )
        self.project = mat(d, 8), take("Add", (8,))
        if next(rest, None) is not None:
            raise ValueError("unexpected speech tokenizer graph: trailing weights")
        self.cos, self.sin = (
            dev(torch.from_numpy(c.copy())) for c in [c for c in const.values() if c.shape == (2048, 64)][:2]
        )
        self.base = 3 ** torch.arange(8, device=device)

    @staticmethod
    def _rotate(x, cos, sin):
        a, b = x.chunk(2, -1)
        return x * cos + torch.cat([-b, a], -1) * sin

    def _network(self, mel: torch.Tensor, frames: torch.Tensor) -> torch.Tensor:
        x = mel[None]
        for w, b in self.stem:
            frames = torch.floor((frames + 1) / 2)
            x = F.gelu(F.conv1d(x, w, b, stride=2, padding=1))
            x = x * _valid(frames, x.shape[2])
        x = x[0].T
        T, d = x.shape
        valid, cos, sin = _valid(frames, T), self.cos[:T], self.sin[:T]
        keys = torch.where(valid > 0, 0.0, float("-inf"))[None, None, None].expand(1, 1, T, T)
        for n1, qkv, memory, out, n2, up, down in self.layers:
            q, k, v = F.linear(F.layer_norm(x, (d,), *n1, eps=1e-5), *qkv).chunk(3, -1)
            m = F.conv1d((v * valid[:, None]).T[None], memory, padding=15, groups=d)[0].T + v
            q, k, v = (t.view(T, self.HEADS, 64).transpose(0, 1) for t in (q, k, v))
            a = F.scaled_dot_product_attention(
                self._rotate(q, cos, sin)[None], self._rotate(k, cos, sin)[None], v[None], attn_mask=keys
            )[0]
            x = x + (F.linear(a.transpose(0, 1).reshape(T, d), *out) + m)
            x = x + F.linear(F.gelu(F.linear(F.layer_norm(x, (d,), *n2, eps=1e-5), *up)), *down)
        level = (F.linear(x, *self.project).tanh() * 0.9990000128746033).round().long() + 1
        return (level * self.base).sum(-1)

    def __call__(self, mel: torch.Tensor) -> torch.Tensor:
        """[128, frames] at 100 frames per second -> token ids at 25 per second"""
        n = ((mel.shape[1] + 1) // 2 + 1) // 2
        return self._run(mel, mel.shape[1], (n + self.STEP - 1) // self.STEP)[:n]


class SpeakerEncoder(_Bucketed):
    """CAM++: 2-D convolutional front end and three densely connected TDNN blocks with context-aware masking.

    The masks are functions of the mean over the utterance and over segments of 100 frames, so they are computed per
    segment.  Reference: the ONNX graph as executed by onnxruntime 1.18 (the version upstream pins).  Newer releases
    rewrite the segment pooling so that a partial last segment is divided by 100 instead of its length, which changes
    the embedding."""

    BLOCKS, CHANNELS = ((12, 1), (24, 2), (16, 2)), 80  # layers, dilation
    STEP, RATIO, LIMIT = 100, 2, 15  # one segment = 200 feature frames; 15 cover 30 s

    def __init__(self, path: str, device, stream):
        self._setup(device, stream)
        nodes = iter(_parameters(path)[0])

        def take(op):
            kind, w = next(nodes)
            if kind != op:
                raise ValueError(f"unexpected speaker model graph: {kind}, wanted {op}")
            return [t.to(device) for t in w]

        def dense(taps=1):  # [out, in, taps] -> matrix for [frames, taps * in]
            w = take("Conv")
            assert w[0].shape[2] == taps
            return w[0].permute(2, 1, 0).reshape(-1, w[0].shape[0]).contiguous(), (
                w[1] if len(w) == 2 else torch.zeros(w[0].shape[0], device=device)
            )

        def norm():  # batch norm in evaluation mode is a scale and a shift
            w = take("BatchNormalization")
            scale, shift, mean, var = w if len(w) == 4 else (1.0, 0.0, *w)
            s = scale / torch.sqrt(var.double() + 1e-5)
            return s.float(), (shift - mean * s).float()

        self.head = [take("Conv") for _ in range(12)]
        self.first = take("Conv")
        self.blocks = [
            ([(norm(), dense(), dense(3), dense(), dense()) for _ in range(n)], norm(), dense()) for n, _ in self.BLOCKS
        ]
        self.dense, self.dense_norm = dense(), norm()
        if next(nodes, None) is not None:
            raise ValueError("unexpected speaker model graph: trailing weights")

    def _network(self, x: torch.Tensor, frames: torch.Tensor) -> torch.Tensor:
        c, valid = iter(self.head), _valid(frames, x.shape[1])

        def conv(y, stride=1, pad=1):
            return F.conv2d(y, *next(c), stride=(stride, 1), padding=pad)

        def relu(y):
            return F.relu(y) * valid

        x = relu(conv(x[None, None]))
        for stride in (2, 1, 2, 1):
            y = conv(relu(conv(x, stride)))
            x = relu(y + (conv(x, stride, 0) if stride == 2 else x))
        x = relu(conv(x, 2)).flatten(1, 2)
        n = torch.floor((frames + 1) / 2)
        x = F.relu(F.conv1d(x, *self.first, stride=2, padding=2))[0].T
        T, S = len(x), len(x) // 100
        valid = _valid(n, T)[:, None]
        count = valid.view(S, 100).sum(1, keepdim=True).clamp(min=1)

        def affine(y, p):
            return torch.addcmul(p[1], y, p[0])

        def full(y, p):
            return torch.addmm(p[1], y, p[0])

        for (layers, last, transit), (_, dilation) in zip(self.blocks, self.BLOCKS):
            grown = torch.cat([x, x.new_zeros(T, 32 * len(layers))], 1)
            width = x.shape[1]
            for bn, bottleneck, local, squeeze, excite in layers:
                y = full(affine(grown[:, :width], bn).relu_(), bottleneck).relu_() * valid
                per_segment = y.view(S, 100, -1).sum(1)
                context = per_segment.sum(0, keepdim=True) / n + per_segment / count
                mask = torch.sigmoid(full(full(context, squeeze).relu_(), excite))
                z = F.pad(y, (0, 0, dilation, dilation))
                near = torch.cat([z[k * dilation : k * dilation + T] for k in range(3)], 1)
                grown[:, width : width + 32] = (full(near, local).view(S, 100, 32) * mask[:, None]).view(T, 32)
                width += 32
            x = full(affine(grown, last).relu_(), transit)
        x = x.relu_() * valid
        mean = x.sum(0) / n
        std = (((x - mean) * valid).square().sum(0) / (n - 1)).sqrt()
        return affine(full(torch.cat([mean, std])[None], self.dense)[0], self.dense_norm)

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        """[frames, 80] -> [192]"""
        return self._run(x.T, len(x), (len(x) + 199) // 200)


class PromptEncoder:
    def __init__(self, model_dir: str, *, device="cuda", stream: torch.cuda.Stream | None = None):
        self.device = torch.device(device)
        self.stream = stream or torch.cuda.Stream(self.device)
        self.spectra = Spectra(self.device)
        self.tokenizer = SpeechTokenizer(f"{model_dir}/speech_tokenizer_v3.onnx", self.device, self.stream)
        self.speaker = SpeakerEncoder(f"{model_dir}/campplus.onnx", self.device, self.stream)
        drain()

    @torch.inference_mode()
    def warm_up(self) -> None:
        """Captures all graphs, so that no request pays for it."""
        self.tokenizer.warm_up()
        self.speaker.warm_up()

    @torch.inference_mode()
    def __call__(self, audio: np.ndarray, rate: int) -> Prompt:
        """Mono fp32 samples of at most 30 s.  Only submits the work; the speech tokens come first, because generation
        can start as soon as they are there.  Not for several threads at a time."""
        seconds = len(audio) / rate
        if seconds > MAX_SECONDS:
            raise PromptError(f"reference audio is {seconds:.1f} s long, the limit is {MAX_SECONDS} s")
        if seconds < MIN_TOKENS / 25:
            raise PromptError("reference audio is too short")
        sent = torch.cuda.Event(blocking=True)
        with torch.cuda.stream(self.stream):
            x = upload(np.ascontiguousarray(audio, np.float32))
            x16 = resample(x, rate, 16000)
            x24 = resample(x, rate, 24000)
            tokens = self.tokenizer(self.spectra.asr_mel(x16))
            n = min(len(tokens), len(x24) // 960)  # exactly two mel frames per token
            if n < MIN_TOKENS:
                raise PromptError("reference audio is too short")
            tokens = tokens[:n].clone()
            host = page_locked(n, torch.int64).copy_(tokens, non_blocking=True)
            sent.record(self.stream)
            mel, speaker = self.spectra.tts_mel(x24)[: 2 * n].clone(), self.speaker(self.spectra.fbank(x16)).clone()
            flush(self.stream)
        return Prompt(tokens, mel, speaker, host, sent, levels(audio, rate)[1])
