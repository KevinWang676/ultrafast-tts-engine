"""Prompt features against upstream's own code path: whisper, Matcha, torchaudio and the ONNX models.

CV3_PROMPTS  recordings, separated by colons; upstream has asset/zero_shot_prompt.wav and asset/cross_lingual_prompt.wav
"""

import concurrent.futures as cf
import io
import os
import subprocess
import sys
import time
import tracemalloc
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import torch
import torch.nn.functional as F

from cv3 import encode
from cv3 import prompt as P

from . import upstream
from .conftest import MODEL

FILES = [p for p in os.environ.get("CV3_PROMPTS", "").split(":") if p]


@pytest.fixture(scope="module")
def ref():
    if not (MODEL and upstream.ROOT and FILES):
        pytest.skip("needs CV3_MODEL, CV3_UPSTREAM and CV3_PROMPTS")
    upstream.import_path()
    import onnxruntime as ort
    import torchaudio
    import torchaudio.compliance.kaldi as kaldi
    import whisper
    from matcha.utils.audio import mel_spectrogram

    opt = ort.SessionOptions()
    opt.log_severity_level, opt.intra_op_num_threads = 3, min(32, os.cpu_count())
    tok = ort.InferenceSession(f"{MODEL}/speech_tokenizer_v3.onnx", opt, providers=["CPUExecutionProvider"])
    # Upstream pins onnxruntime 1.18.  Later optimisers change the speaker model's pooling (see SpeakerEncoder): run it
    # unoptimised.
    raw = ort.SessionOptions()
    raw.log_severity_level, raw.graph_optimization_level = 3, ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    camp = ort.InferenceSession(f"{MODEL}/campplus.onnx", raw, providers=["CPUExecutionProvider"])
    # ONNX Runtime's CUDA convolutions run in TF32, so the CPU is the fp32 reference; the difference between the two is
    # reported.
    gpu = ort.InferenceSession(
        f"{MODEL}/speech_tokenizer_v3.onnx", opt, providers=["CUDAExecutionProvider", "CPUExecutionProvider"]
    )

    def features(x: np.ndarray, rate: int):
        """CosyVoiceFrontEnd._extract_{speech_token,speech_feat,spk_embedding} on already decoded audio."""

        def load(sr):
            return (
                torch.from_numpy(x)[None]
                if sr == rate
                else torchaudio.transforms.Resample(orig_freq=rate, new_freq=sr)(torch.from_numpy(x)[None])
            )

        s16 = load(16000)
        w = whisper.log_mel_spectrogram(s16, n_mels=128)
        t, t_gpu = (
            s.run(None, {"feats": w.numpy(), "feats_length": np.array([w.shape[2]], dtype=np.int32)})[0].flatten()
            for s in (tok, gpu)
        )
        s24 = load(24000)

        def mel(y):
            return mel_spectrogram(
                y,
                n_fft=1920,
                num_mels=80,
                sampling_rate=24000,
                hop_size=480,
                win_size=1920,
                fmin=0,
                fmax=None,
                center=False,
            )[0].T

        m, m_exact = mel(s24), exact_mel(s24)
        f = kaldi.fbank(s16, num_mel_bins=80, dither=0, sample_frequency=16000)
        f = f - f.mean(dim=0, keepdim=True)
        e = camp.run(None, {camp.get_inputs()[0].name: f[None].numpy()})[0].flatten()
        n = min(m.shape[0] // 2, len(t))
        return t[:n], m[: 2 * n], m_exact[: 2 * n], torch.from_numpy(e), int((t[:n] != t_gpu[:n]).sum())

    def exact_mel(y):
        """Upstream's formula with its own fp32 window and filters, evaluated in fp64."""
        from matcha.utils import audio

        spec = torch.stft(
            torch.nn.functional.pad(y[None], (720, 720), mode="reflect")[0].double(),
            1920,
            480,
            window=audio.hann_window["cpu"].double(),
            center=False,
            return_complex=True,
        )
        return (
            (audio.mel_basis["None_cpu"].double() @ (spec.real**2 + spec.imag**2 + 1e-9).sqrt())[0]
            .clamp(min=1e-5)
            .log()
            .T
        )

    return features


@pytest.fixture(scope="module")
def encoder():
    if not MODEL:
        pytest.skip("needs CV3_MODEL")
    return P.PromptEncoder(MODEL)


def variants():
    """Different lengths, rates, levels and noise made from the given recordings."""
    import torchaudio.functional as AF

    rng = np.random.default_rng(0)
    for path in FILES:
        x, rate = P.decode_audio(Path(path).read_bytes())
        yield f"{os.path.basename(path)}", x, rate
        for sr in (16000, 22050, 24000, 44100, 48000):
            if sr != rate:
                yield f"  at {sr} Hz", AF.resample(torch.from_numpy(x)[None], rate, sr)[0].numpy(), sr
        yield "  first 1.03 s", x[: int(1.03 * rate)], rate
        yield "  quiet", x * 0.05, rate
        yield "  noisy", (x + rng.normal(0, 0.01, len(x))).astype(np.float32), rate
        yield "  repeated to 29.9 s", np.tile(x, 40)[: int(29.9 * rate)], rate


def test_features_match_upstream(ref, encoder):
    total = wrong = upstream_gpu = 0
    err_exact, err_up, own, worst_cos = 0.0, 0.0, 0.0, 1.0

    def top(a, b):
        return (a - b).abs().max().item()

    for name, x, rate in variants():
        t, m, m_exact, e, u = ref(x, rate)
        p = encoder(x, rate)
        encoder.stream.synchronize()
        bad = int((p.tokens != t).sum()) if len(t) == len(p.tokens) else len(t)
        mel = p.mel.cpu().double()
        d = top(mel, m_exact), top(mel, m), top(m, m_exact)
        cos = torch.cosine_similarity(p.speaker.cpu().double(), e.double(), 0).item()
        print(
            f"{name:28s} {len(x) / rate:5.2f} s  tokens {len(t):3d} wrong {bad}  "
            f"mel max error {d[0]:.1e} (upstream's own {d[2]:.1e})  speaker 1-cos {1 - cos:.1e}"
        )
        total, wrong, upstream_gpu, worst_cos = total + len(t), wrong + bad, upstream_gpu + u, min(worst_cos, cos)
        err_exact, err_up, own = max(err_exact, d[0]), max(err_up, d[1]), max(own, d[2])
    print(
        f"{total} tokens, {wrong} differ (upstream on CUDA: {upstream_gpu}); mel vs exact formula {err_exact:.1e}, "
        f"vs upstream {err_up:.1e}, upstream vs exact {own:.1e}; speaker cosine >= {worst_cos:.8f}"
    )
    assert wrong == 0 and worst_cos >= 0.99999
    assert err_exact <= 5e-6 and err_up <= own + 5e-6  # see "Changes" in docs/ACCEPTANCE.md


def test_every_length_uses_the_same_plans(encoder, monkeypatch):
    """A Fourier transform or convolution of a new size has to be planned first, which takes the CPU up to 3 ms.  All
    plans are kept."""
    rng, transforms = np.random.default_rng(0), torch.backends.cuda.cufft_plan_cache
    convolutions, conv1d = set(), F.conv1d
    encoder.warm_up()  # the networks run as graphs from here on
    monkeypatch.setattr(F, "conv1d", lambda x, *a, **k: convolutions.add(x.shape) or conv1d(x, *a, **k))
    encoder(rng.normal(0, 0.1, 24000).astype(np.float32), 24000)
    before = transforms.size, len(convolutions)
    for _ in range(10):
        encoder(rng.normal(0, 0.1, rng.integers(12000, 700000)).astype(np.float32), 24000)
    assert (transforms.size, len(convolutions)) == before and all(before)


@pytest.mark.parametrize("orig", [44101, 47999, 16001, 767999])
def test_resampling_between_unrelated_rates(orig):
    """No memory explosion, and the same filter as for ordinary rates."""
    if not torch.cuda.is_available():
        pytest.skip("needs a GPU")

    def tone(rate):
        return torch.sin(2 * np.pi * 440.0 * torch.arange(2 * rate, dtype=torch.float64) / rate).float().cuda()

    torch.cuda.reset_peak_memory_stats()
    before = torch.cuda.memory_allocated()
    y = P.resample(tone(orig), orig, 24000)
    assert torch.cuda.max_memory_allocated() - before < 512 << 20
    assert len(y) == 48000 and (y - tone(24000))[200:-200].abs().max() < 2e-3


def test_direct_resampling_equals_the_filter_bank(monkeypatch):
    if not torch.cuda.is_available():
        pytest.skip("needs a GPU")
    x = torch.randn(30000, generator=torch.Generator().manual_seed(0)).cuda()
    for orig, new in ((44100, 16000), (22050, 24000), (8000, 24000), (96000, 16000)):
        bank = P.resample(x, orig, new)
        with monkeypatch.context() as m:
            # Hides the common factor.
            m.setattr(
                P, "_reduced", lambda o, n, f=P._reduced: tuple(v * k for v, k in zip(f(o, n), (1009, 1009, 1009.0)))
            )
            direct = P.resample(x, orig, new)
        # The bank (like torchaudio's) rounds its phase offsets to fp32: an error of up to 2^-25 periods, that is base *
        # 2^-25 zero crossings, which the filter (total variation below 4) passes on to the output.
        limit = 4 * x.abs().max().item() * P._reduced(orig, new)[2] * 2**-25 + 2e-6
        assert len(bank) == len(direct) and (bank - direct).abs().max() < limit


def test_mel_filters_match_librosa_and_whisper():
    librosa = pytest.importorskip("librosa")
    for args in ((24000, 1920, 80), (16000, 400, 128)):
        assert (
            np.abs(P.mel_filters(*args) - librosa.filters.mel(sr=args[0], n_fft=args[1], n_mels=args[2])).max() < 1e-8
        )


def tone(fmt: str, seconds: int = 1, rate: int = 0, channels: int = 1) -> bytes:
    """440 Hz with an amplitude of 0.3 for a second, then silence."""
    import av
    import soundfile as sf

    t = np.arange(24000 * seconds) / 24000
    x = (0.3 * np.sin(2 * np.pi * 440 * t) * (t < 1)).astype(np.float32)
    buf = io.BytesIO()
    if fmt in ("wav", "flac"):
        sf.write(buf, np.stack([x, x], 1), 24000, format=fmt)
    else:
        codec, box, usual = {
            "ogg": ("libopus", "ogg", 48000),
            "mp3": ("libmp3lame", "mp3", 24000),
            "m4a": ("aac", "mp4", 24000),
            "aac": ("aac", "adts", 24000),
            "webm": ("libopus", "webm", 48000),
        }[fmt]
        rate, layout = rate or usual, {1: "mono", 2: "stereo"}[channels]
        y = np.interp(np.arange(rate * seconds) / rate, t, x).astype(np.float32)
        with av.open(buf, "w", format=box) as out:
            s = out.add_stream(codec, rate=rate, layout=layout)
            f = av.AudioFrame.from_ndarray(np.stack([y] * channels), format="fltp", layout=layout)
            f.sample_rate = rate
            fifo = av.AudioFifo()
            fifo.write(f)
            for part in fifo.read_many(s.frame_size or 1024, partial=True):
                out.mux(s.encode(part))
            out.mux(s.encode(None))
    return buf.getvalue()


def pitch(y: np.ndarray, rate: int) -> float:
    return np.fft.rfftfreq(len(y), 1 / rate)[np.abs(np.fft.rfft(y)).argmax()]


@pytest.mark.parametrize("fmt", ["wav", "flac", "ogg", "mp3", "m4a", "aac", "webm"])
def test_decodes_common_formats(fmt):
    y, rate = P.decode_audio(tone(fmt))
    assert abs(len(y) / rate - 1) < 0.15 and abs(pitch(y, rate) - 440) < 5
    assert abs(y).max() == pytest.approx(0.3, abs=0.05)


@pytest.mark.parametrize("fmt", ["wav", "flac"])
def test_files_of_unknown_length(fmt):
    """That is what programs write that cannot go back to the start of their output."""
    data = bytearray(tone(fmt))
    if fmt == "wav":
        assert data[36:40] == b"data"
        data[40:44] = bytes(4)
    else:
        data[21] &= 0xF0  # the last 36 bits of these bytes are the number of samples
        data[22:26] = bytes(4)
    y, rate = P.decode_audio(bytes(data))
    assert len(y) == rate == 24000


@pytest.mark.parametrize("fmt, change", [("mp3", {}), ("aac", {}), ("aac", {"rate": 48000}), ("aac", {"channels": 2})])
def test_joined_files_are_read_to_the_end(fmt, change):
    """The header of an MP3 file knows nothing of what was appended; the format of AAC can change on the way."""
    y, rate = P.decode_audio(tone(fmt) + tone(fmt, **change))
    assert rate == 24000 and abs(len(y) / rate - 2) < 0.2
    for part in np.array_split(y, 2):
        assert abs(pitch(part, rate) - 440) < 5 and part.std() == pytest.approx(0.3 / 2**0.5, rel=0.1)


def test_impossible_frames_are_skipped():
    """A damaged packet can make the AAC decoder believe in 28 channels."""
    import av

    from cv3 import decode

    def frame(layout):
        f = av.AudioFrame(format="fltp", layout=layout, samples=1024)
        f.sample_rate = 44100
        return f

    out = list(decode.uniform(map(frame, ("stereo", "28 channels", "stereo", "mono"))))
    assert {(f.format.name, f.layout.name) for f in out} == {("flt", "stereo")}
    assert sum(f.samples for f in out) == 3 * 1024


@pytest.mark.parametrize(
    "text",
    [
        "ffconcat version 1.0\nfile voice.wav\n",
        "#EXTM3U\n#EXT-X-TARGETDURATION:1\n#EXTINF:1,\nfile://{here}/voice.wav\n#EXT-X-ENDLIST\n",
        "v=0\r\no=- 0 0 IN IP4 127.0.0.1\r\ns=x\r\nc=IN IP4 127.0.0.1\r\nt=0 0\r\nm=audio 45678 RTP/AVP 0\r\n",
    ],
)
def test_playlists_are_not_followed(text, tmp_path, monkeypatch):
    """FFmpeg would read any file of this computer, or wait for a broadcast."""
    (tmp_path / "voice.wav").write_bytes(tone("wav"))
    monkeypatch.chdir(tmp_path)
    decode, start = P._FFmpeg(), time.perf_counter()
    with pytest.raises(P.PromptError):
        decode(text.format(here=tmp_path).encode())
    assert time.perf_counter() - start < 3


@pytest.mark.parametrize(
    "program, error, reason",
    [
        ("while True: pass", P.PromptError, "too long"),
        ("import os; os.kill(os.getpid(), 6)", P.PromptError, r"decoder failed \(-6\)"),
        ("import sys; sys.exit('no idea')", P.PromptError, "no idea"),
        ("import os; os.kill(os.getpid(), 9)", RuntimeError, "was killed"),  # by the system, not because of the file
        ("import os; os.kill(os.getpid(), 15)", RuntimeError, "was killed"),
    ],
)
def test_the_decoder_may_hang_or_crash(program, error, reason, monkeypatch):
    def start(self):
        pipes = dict.fromkeys(("stdin", "stdout", "stderr"), subprocess.PIPE)
        no_dump = "import resource; resource.setrlimit(resource.RLIMIT_CORE, (0, 0))"
        return subprocess.Popen([sys.executable, "-c", f"{no_dump}\n{program}"], **pipes)

    monkeypatch.setattr(P._FFmpeg, "_start", start)
    monkeypatch.setattr(P._FFmpeg, "SECONDS", 1)
    decode, begin = P._FFmpeg(), time.perf_counter()
    try:
        with pytest.raises(error, match=reason):
            decode(tone("m4a"))
        assert time.perf_counter() - begin < 3
    finally:
        with decode._next as spare:
            spare.kill()


def test_a_signal_for_the_service_does_not_reach_the_decoder():
    """Ctrl+C in a terminal goes to the whole group of processes."""
    with P._FFmpeg()._start() as process:
        assert os.getpgid(process.pid) == process.pid != os.getpgid(0)
        process.kill()


def test_many_recordings_at_once():
    files = [tone("m4a", seconds) for seconds in range(1, 9)]
    P.decode_audio(files[0])
    P._with_ffmpeg._next.kill()  # it should not matter if something ends the spare process
    with cf.ThreadPoolExecutor(len(files)) as pool:
        lengths = [len(y) / rate for y, rate in pool.map(P.decode_audio, files)]
    assert np.abs(np.array(lengths) - range(1, 9)).max() < 0.15


@pytest.mark.parametrize("fmt", ["flac", "ogg", "mp3", "m4a", "webm"])
def test_small_files_cannot_fill_the_memory(fmt):
    data = tone(fmt, 600)
    tracemalloc.start()
    with pytest.raises(P.PromptError, match="too long"):
        P.decode_audio(data)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert len(data) < 5e6 and peak < 20e6  # everything would be 58 to 115 MB


def test_the_limit_counts_all_channels():
    file = io.BytesIO()
    sf.write(file, np.zeros((12 * 192000, 8), np.int16), 192000, format="FLAC")
    tracemalloc.start()
    with pytest.raises(P.PromptError, match="samples of all channels"):
        P.decode_audio(file.getvalue())
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert peak < 80e6


@pytest.mark.parametrize("fmt", ["m4a", "mp3"])
def test_damaged_packets_are_skipped(fmt):
    """The damage is in the second quarter.  If decoding ended there, at least half of the second would be missing."""
    good, rng = tone(fmt), np.random.default_rng(0)
    for _ in range(20):
        data = bytearray(good)
        at = rng.integers(len(data) // 4, len(data) // 2)
        data[at : at + 8] = rng.bytes(8)
        y, rate = P.decode_audio(bytes(data))
        assert abs(len(y) / rate - 1) < 0.3


@pytest.mark.parametrize(
    "data",
    [
        b"",
        b"not audio at all" * 100,
        encode.wav(np.zeros(16000, np.int16), 16000),
        b"RIFF\x00\x00\x00\x00WAVEfmt ",
        b"ID3" + bytes(500),
    ],
)
def test_garbage_is_a_client_error(data):
    with pytest.raises(P.PromptError):
        P.decode_audio(data)


def test_length_limits(encoder):
    for seconds in (0.0, 0.1, 30.2):
        with pytest.raises(P.PromptError):
            encoder(np.zeros(int(seconds * 16000), np.float32), 16000)
