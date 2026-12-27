"""WAV and Ogg Opus (no GPU needed)"""

import io

import av
import numpy as np
import pytest
import soundfile as sf

from itts import encode


def decode(data: bytes) -> np.ndarray:
    with av.open(io.BytesIO(data)) as c:
        to = av.AudioResampler(format="s16", layout="mono", rate=24000)
        frames = [*c.decode(audio=0), None]  # None: what the resampler still holds
        return np.concatenate([g.to_ndarray()[0] for f in frames for g in to.resample(f)])


def packets(data: bytes) -> list[bytes]:
    return [bytes(p) for p in av.open(io.BytesIO(data)).demux(audio=0) if p.size]


@pytest.fixture(scope="module")
def speech() -> np.ndarray:
    """40 s of something like speech: syllables of a voice that glides, some hiss, pauses"""
    rng, rate = np.random.default_rng(0), encode.RATE
    out = []
    while sum(map(len, out)) < 40 * rate:
        n = int(rng.uniform(0.12, 0.4) * rate)
        t = np.arange(n) / rate
        pitch = (
            2 * np.pi * np.cumsum(rng.uniform(100, 220) * (1 + 0.2 * np.sin(2 * np.pi * rng.uniform(1, 4) * t))) / rate
        )
        x = sum(
            np.sin(k * pitch) * np.exp(-(((k * 160 - f) / 500) ** 2))
            for k in range(1, 22)
            for f in rng.uniform(300, 3000, 2)
        )
        out += [
            (x + rng.normal(0, 0.05, n)) * np.hanning(n) * rng.uniform(0.3, 1),
            np.zeros(int(rng.uniform(0, 0.15) * rate)),
        ]
    x = np.concatenate(out)[: 40 * rate]
    return (x / np.abs(x).max() * 25000).astype(np.int16)


def test_wav_is_that_of_upstream(speech):
    for pcm in (speech[:0], speech[:1], speech[:24001]):
        theirs = io.BytesIO()
        sf.write(theirs, pcm, 24000, format="WAV")  # as in upstream's api_server.py
        assert encode.wav(pcm) == theirs.getvalue()


def test_checksum():
    def slow(data, crc=0):
        for b in data:
            crc ^= b << 24
            for _ in range(8):
                crc = (crc << 1) ^ (0x04C11DB7 if crc & 0x80000000 else 0)
        return crc & 0xFFFFFFFF

    for data in (b"", b"OggS", bytes(range(256)) * 3):
        assert encode._crc(data) == slow(data)


def test_packets_in_one_piece_are_those_of_ffmpeg(speech):
    out = io.BytesIO()
    with av.open(out, "w", format="ogg") as c:
        s = c.add_stream("libopus", rate=24000, options={"application": "voip", "vbr": "on"})
        s.bit_rate, s.layout = 32000, "mono"
        f = av.AudioFrame.from_ndarray(speech[None], format="s16", layout="mono")
        f.sample_rate, f.pts = 24000, 0
        c.mux(s.encode(f))
        c.mux(s.encode(None))
    assert packets(encode.opus(speech, threads=1)) == packets(out.getvalue())


@pytest.mark.parametrize("samples", [480, 2400, 24000, 24000 * 7 + 11, 24000 * 40])
def test_opus_has_the_same_length_and_sound(speech, samples):
    pcm = speech[:samples]
    data = encode.opus(pcm)
    out = decode(data)
    assert len(data) >= encode.MIN_FILE and len(out) == len(pcm)
    if samples > 24000:
        assert np.corrcoef(pcm[2000:-2000].astype(float), out[2000:-2000].astype(float))[0, 1] > 0.9


@pytest.mark.parametrize("cuts", [[], [30000], [100, 9000, 200000], [24000 * k for k in range(1, 40)]])
def test_a_clip_that_becomes_known_in_parts(speech, cuts):
    file = encode.OpusFile()
    for part in np.split(speech, cuts):
        file.add(part)
    out = decode(file.finish())
    assert len(out) == len(speech)

    def noise(x):
        return np.square(x.astype(float) - speech).reshape(-1, 480).sum(1)

    once = noise(decode(encode.opus(speech, threads=1)))
    assert noise(out).sum() < 1.1 * once.sum()  # the joints cannot be heard


def test_pieces_are_balanced(speech):
    for pieces, count in ((2, 40), (9, 196), (12, 240), (12, 2000)):
        sizes = np.diff(encode._cuts(encode._around(np.resize(speech, count * encode.FRAME)), pieces))
        assert (
            len(sizes) == pieces
            and sizes.sum() == count
            and sizes.min() > 0
            and sizes.max() <= 1.2 * count / pieces + 1
        )


def test_bit_rates():
    assert encode.bits("32k") == 32000 and encode.bits(" 24000 ") == 24000
    for text in ("", "fast", "1", "1000k", "nan"):
        with pytest.raises(ValueError):
            encode.bits(text)
