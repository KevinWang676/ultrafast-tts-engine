"""Transport encoders.  Needs only PyAV; a speech recording (CV3_PROMPTS) for the comparison of parallel and sequential
encoding."""

import io
import os
import wave
from pathlib import Path

import av
import numpy as np
import pytest

from cv3 import encode
from cv3.prompt import decode_audio

FILES = [p for p in os.environ.get("CV3_PROMPTS", "").split(":") if p]


def decode(data: bytes) -> np.ndarray:
    with av.open(io.BytesIO(data)) as c:
        to = av.AudioResampler(format="s16", layout="mono", rate=24000)
        frames = [*c.decode(audio=0), None]  # None: what the resampler still holds
        return np.concatenate([g.to_ndarray()[0] for f in frames for g in to.resample(f)])


@pytest.fixture(scope="module")
def speech():
    if not FILES:
        pytest.skip("needs CV3_PROMPTS")
    from scipy.signal import resample_poly

    clips = []
    for path in FILES:
        x, rate = decode_audio(Path(path).read_bytes())
        x = np.asarray(x, np.float64).reshape(-1)
        clips.append(resample_poly(x, 24000, rate))
    return (np.concatenate(clips * 4)[: 24000 * 40].clip(-1, 1) * 32767).astype(np.int16)


def test_wav():
    pcm = np.arange(-3000, 3000, dtype=np.int16)
    with wave.open(io.BytesIO(encode.wav(pcm))) as w:
        assert (w.getnchannels(), w.getsampwidth(), w.getframerate(), w.getnframes()) == (1, 2, 24000, len(pcm))
        assert (np.frombuffer(w.readframes(len(pcm)), "<i2") == pcm).all()


def test_ogg_crc():
    def slow(data, crc=0):
        for b in data:
            crc ^= b << 24
            for _ in range(8):
                crc = (crc << 1) ^ (0x04C11DB7 if crc & 0x80000000 else 0)
        return crc & 0xFFFFFFFF

    for data in (b"", b"OggS", bytes(range(256)) * 3):
        assert encode._ogg_crc(data) == slow(data)


def test_sequential_opus_is_ffmpegs(speech):
    out = io.BytesIO()
    with av.open(out, "w", format="ogg") as c:
        s = c.add_stream("libopus", rate=24000, options={"application": "voip", "vbr": "on"})
        s.bit_rate, s.layout = 32000, "mono"
        f = av.AudioFrame.from_ndarray(speech[None], format="s16", layout="mono")
        f.sample_rate, f.pts = 24000, 0
        c.mux(s.encode(f))
        c.mux(s.encode(None))

    def packets(data):
        return [bytes(p) for p in av.open(io.BytesIO(data)).demux(audio=0) if p.size]

    ours = encode.opus_packets(speech, threads=1)
    assert ours[0] == packets(out.getvalue()) == packets(encode.ogg_opus(*ours, len(speech)))


@pytest.mark.parametrize("fmt", ["wav", "mp3", "opus"])
@pytest.mark.parametrize("samples", [2400, 24000, 24000 * 7 + 11, 24000 * 40])
def test_round_trip(speech, fmt, samples):
    pcm = speech[:samples]
    out = decode(encode.encode(pcm, fmt))
    assert len(out) == len(pcm) or fmt == "mp3" and 0 <= len(out) - len(pcm) < 2400
    if samples < 5000:
        return  # too short to be compared
    n = min(len(pcm), len(out))
    a, b = pcm[:n].astype(float), out[:n].astype(float)
    shift = 0 if fmt != "mp3" else np.argmax(np.correlate(b[:4000], a[1000:3000])) - 1000
    assert abs(shift) < 1500
    assert np.corrcoef(a[2000 : n - 2000], b[2000 + shift : n - 2000 + shift])[0, 1] > 0.9


def test_even_tiny_clips_have_the_minimum_size(speech):
    for samples in (480, 1200, 4800):
        data = encode.opus(speech[24000:][:samples])
        assert len(data) >= encode.MIN_FILE and len(decode(data)) == samples


def test_pieces_are_balanced(speech):
    for pieces, packets in ((2, 40), (9, 196), (12, 240), (12, 2000)):
        pcm = np.resize(speech, packets * 480)
        cuts = encode._cuts(pcm, pieces)
        sizes = np.diff(cuts)
        assert (
            cuts[0] == 0
            and cuts[-1] == packets
            and len(sizes) == pieces
            and sizes.min() > 0
            and sizes.max() <= 1.2 * packets / pieces + 1
        )


def test_parallel_opus_is_as_good_as_sequential(speech):
    """Noise relative to the signal in the 100 ms after each joint, against the same place in the sequential encoding;
    also with joints forced into the loudest places instead of the quietest."""

    def noise(packets, skip):
        out = decode(encode.ogg_opus(packets, skip, len(speech))).astype(float)
        return np.square(out - speech).reshape(-1, 480).sum(1), np.square(speech.astype(float)).reshape(-1, 480).sum(1)

    single = encode.opus_packets(speech, threads=1)
    base, _ = noise(*single)
    padded = np.zeros(len(single[0]) * 480, np.int16)
    padded[: len(speech)] = speech
    energy = np.square(padded.reshape(-1, 480).astype(float)).sum(1)
    around = energy[1:] + energy[:-1]
    n, results = len(single[0]), {}
    for kind in ("quiet", "loud"):
        ratios = []
        for shift in range(0, 40, 4):  # many different sets of joints
            cuts = [0]
            for m in range(50 + shift, n - 30, 50):
                near = around[m - 4 : m + 5]
                cuts.append(m - 3 + int(np.argmin(near) if kind == "quiet" else np.argmax(near)))
            cuts.append(n)
            joined, _ = noise(
                [p for a, b in zip(cuts, cuts[1:]) for p in encode._encode_piece(padded, a, b)], single[1]
            )
            for c in cuts[1:-1]:
                w = slice(max(c - 1, 0), c + 5)
                ratios.append((joined[w].sum() + 1e3) / (base[w].sum() + 1e3))
        r = 10 * np.log10(np.array(ratios))
        results[kind] = r
        print(
            f"{kind:5s} joints: {len(r)}, noise next to them against sequential: mean {r.mean():+.2f} dB, "
            f"median {np.median(r):+.2f}, 95 % {np.quantile(r, 0.95):+.2f}, max {r.max():+.2f}"
        )
    assert results["quiet"].mean() < 0.5 and np.quantile(results["quiet"], 0.95) < 3
