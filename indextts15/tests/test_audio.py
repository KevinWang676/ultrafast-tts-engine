"""Recordings of any format -> samples (no GPU needed)"""

import concurrent.futures as cf
import io
import os
import signal
import struct
import subprocess
import sys
import threading
import time
import tracemalloc

import av
import numpy as np
import pytest
import soundfile as sf

from itts import audio

RATE = 24000
NOISE = np.random.default_rng(0).uniform(-0.5, 0.5, (3 * 48000, 2)).astype(np.float32)
TAGS = b"".join(b"TXXX" + struct.pack(">I2x", 9) + b"\3%06d\0x" % i for i in range(200_000))
MINUTES = b"ID3\4\0\0" + bytes(len(TAGS) >> s & 127 for s in (21, 14, 7, 0)) + TAGS + bytes(5000)  # to decode this


def file(x: np.ndarray, rate: int, **options) -> bytes:
    out = io.BytesIO()
    sf.write(out, x, rate, **options)
    return out.getvalue()


def tone(rate: int, channels: int) -> np.ndarray:
    """three seconds, level 0.35"""
    x = 0.5 * np.sin(2 * np.pi * 440 / rate * np.arange(3 * rate))
    return np.repeat(x[:, None], channels, 1).astype(np.float32)


def level(x: np.ndarray) -> float:
    return np.sqrt(np.mean(x**2))


def compressed(x: np.ndarray, rate: int, container: str = "mp3", codec: str = "libmp3lame") -> bytes:
    out, layout = io.BytesIO(), {1: "mono", 2: "stereo"}[x.shape[1]]
    with av.open(out, "w", format=container) as c:
        s = c.add_stream(codec, rate=rate)
        s.layout = layout
        f = av.AudioFrame.from_ndarray(x.T.copy(), format="fltp", layout=layout)
        f.sample_rate, f.pts = rate, 0
        to = av.AudioResampler(format=s.format, layout=layout, rate=rate, frame_size=s.frame_size or 0)
        for g in [*to.resample(f), *to.resample(None)]:
            c.mux(s.encode(g))
        c.mux(s.encode(None))
    return out.getvalue()


@pytest.mark.parametrize("subtype", ["PCM_16", "PCM_24", "FLOAT", "PCM_U8", "DOUBLE"])
@pytest.mark.parametrize("rate", [8000, 16000, 44100, 48000])
@pytest.mark.parametrize("endian", ["LITTLE", "BIG"])
def test_wav_as_soundfile_reads_it(subtype, rate, endian):
    data = file(NOISE, rate, format="WAV", subtype=subtype, endian=endian)
    x, got = audio.decode(data)
    want, _ = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)  # as torchaudio.load
    assert got == rate and x.dtype == np.float32 and np.array_equal(x.T, want)


@pytest.mark.parametrize(
    "container, codec", [("mp3", "libmp3lame"), ("ipod", "aac"), ("ogg", "libopus"), ("webm", "libopus")]
)
def test_other_formats(container, codec):
    x, rate = audio.decode(compressed(tone(48000, 2), 48000, container, codec))
    assert rate == 48000 and x.shape[0] == 2 and abs(x.shape[1] - 3 * 48000) < 3000
    assert abs(level(x[0, 48000:96000]) - 0.35) < 0.03


@pytest.mark.parametrize("channels", [1, 2, 9])
def test_samples_survive_the_way_through_the_other_process(channels):
    x = np.random.default_rng(1).uniform(-0.5, 0.5, (RATE, channels)).astype(np.float32)
    data = bytearray(file(x, RATE, format="WAV", subtype="FLOAT"))
    size = data.index(b"data") + 4
    data[size : size + 4] = bytes(4)  # as from a program that could not go back; libsndfile believes that it is empty
    got, rate = audio.decode(bytes(data))
    assert rate == RATE and got.dtype == np.float32 and np.array_equal(got, x.T)


def test_a_file_that_was_joined_from_several():
    """It keeps the sample rate and the channels of the first one."""
    for first, second in (((44100, 2), (22050, 1)), ((22050, 1), (44100, 2))):
        x, rate = audio.decode(b"".join(compressed(tone(*kind), kind[0]) for kind in (first, second)))
        assert (rate, len(x)) == first and abs(x.shape[1] - 6 * rate) < 0.2 * rate
        before, after = (level(x[:, s * rate : (s + 1) * rate]) for s in (1, 4))
        assert 0.6 * before < after < 1.01 * before


def test_limits():
    def seconds(s: float, rate: int = 8000) -> bytes:
        return file(np.zeros(round(s * rate), np.float32) + 0.1, rate, format="WAV")

    assert audio.decode(seconds(106.6))[0].shape == (1, 852800)
    for data, reason in (
        (seconds(106.8), "too long"),
        (seconds(0.04), "too short"),
        (seconds(0), "empty|cannot be decoded"),
        (file(np.zeros((9_000_000, 8), np.int16), 96000, format="WAV"), "too large, the limit is 67108864"),
    ):
        with pytest.raises(audio.RecordingError, match=reason):
            audio.decode(data)


@pytest.mark.parametrize(
    "data",
    [
        b"",
        b"RIFF",
        b"<html>404</html>" * 100,
        NOISE.tobytes()[:50000],
        file(NOISE * np.nan, 48000, format="WAV", subtype="FLOAT"),
        file(NOISE, 48000, format="WAV")[:44],
    ],
    ids=["empty", "header", "web page", "noise", "not a number", "no samples"],
)
def test_garbage(data):
    with pytest.raises(audio.RecordingError):
        audio.decode(data)


@pytest.mark.parametrize("name", ["FLAC", "MP3"])  # decoded by libsndfile, and by FFmpeg
def test_hours_of_silence_in_a_small_file_are_not_decoded(name):
    second, out = np.zeros((48000, 2), np.float32), io.BytesIO()
    with sf.SoundFile(out, "w", 48000, 2, format=name) as f:
        for _ in range(1200):  # these 20 minutes would take 461 MB
            f.write(second)
    tracemalloc.start()
    try:
        with pytest.raises(audio.RecordingError, match="too long"):
            audio.decode(out.getvalue())
        assert tracemalloc.get_traced_memory()[1] < 3.1 * 107 * second.nbytes
    finally:
        tracemalloc.stop()


def test_files_of_the_host_stay_closed(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "secret.wav").write_bytes(file(NOISE, 48000, format="WAV"))
    playlist = b"ffconcat version 1.0\nfile secret.wav\n"
    with av.open(io.BytesIO(playlist)) as box:  # FFmpeg would do it
        assert next(box.decode(audio=0)).samples
    with pytest.raises(audio.RecordingError, match="cannot be decoded"):
        audio._FFmpeg()(playlist)  # with a process that starts in this directory


@pytest.fixture
def ffmpeg():
    """with its processes waiting"""
    pool = audio._FFmpeg()
    pool._refill()
    yield pool
    pool._starter.shutdown()
    for process in pool._ready:
        with process:
            process.kill()


def test_the_recordings_of_a_request_do_not_wait_for_a_decoder(ffmpeg):
    data, waiting = compressed(NOISE, 48000), list(ffmpeg._ready)
    assert len(waiting) == audio.AT_ONCE
    with cf.ThreadPoolExecutor(audio.AT_ONCE) as readers:
        results = list(readers.map(ffmpeg, [data] * audio.AT_ONCE))
    assert [process.returncode for process in waiting] == [0] * audio.AT_ONCE
    assert all(np.array_equal(x, results[0][0]) for x, _ in results)
    ffmpeg._starter.submit(int).result()  # what was submitted before is done then
    assert len(ffmpeg._ready) == audio.AT_ONCE and not set(waiting) & set(ffmpeg._ready)


def test_decoders_that_were_killed_are_replaced(ffmpeg):
    data = compressed(NOISE, 48000)
    want, _ = audio.decode(data)
    subprocess.run(["kill", "-9", *(str(process.pid) for process in ffmpeg._ready)], check=True)
    time.sleep(0.2)
    assert np.array_equal(ffmpeg(data)[0], want)


@pytest.mark.parametrize("number", [signal.SIGKILL, signal.SIGTERM])
def test_the_recording_is_not_to_blame_for_a_decoder_that_was_killed(ffmpeg, number):
    threading.Timer(0.5, ffmpeg._ready[0].send_signal, [number]).start()  # the one that comes next
    with pytest.raises(audio.DecoderLost, match="was killed"):
        ffmpeg(MINUTES)


def test_the_recording_is_not_to_blame_if_there_is_no_decoder(monkeypatch):
    monkeypatch.setattr(sys, "executable", "/missing/python")
    with pytest.raises(audio.DecoderLost, match="cannot start a decoder for the recording: No such file") as error:
        audio._FFmpeg()(compressed(NOISE, 48000))
    assert "/missing" not in str(error.value)


def test_a_signal_for_the_service_does_not_reach_the_decoders(ffmpeg):
    """Ctrl+C in a terminal goes to the whole group of processes."""
    assert all(os.getpgid(process.pid) == process.pid != os.getpgid(0) for process in ffmpeg._ready)
