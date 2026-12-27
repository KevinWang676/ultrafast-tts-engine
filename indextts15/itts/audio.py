"""Recordings of voices: files of any common format -> samples."""

from __future__ import annotations

import collections
import concurrent.futures as cf
import contextlib
import io
import signal
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

RATE = 24000  # to which the voice encoder resamples
SHORTEST, LONGEST = 1024, 2_560_511  # samples at that rate: what the networks can process, upstream has the same limits
MAX_SECONDS = LONGEST // RATE
MAX_VALUES = 1 << 26  # of all channels together
AT_ONCE = 5  # so many recordings of a request are decoded at the same time
FROM_OUTSIDE = signal.SIGKILL, signal.SIGTERM, signal.SIGINT, signal.SIGHUP  # Linux kills when there is no memory left


class RecordingError(ValueError):
    """The recording cannot be used."""


class DecoderLost(RuntimeError):
    """The recording could not be decoded, for a reason that has nothing to do with it; another attempt may succeed."""


def _too_many(rate: int, channels: int) -> int:
    """Samples per channel at which decoding stops, because the recording is too long anyway.  A file of a megabyte can
    contain hours of silence."""
    return min((MAX_SECONDS + 1) * rate, MAX_VALUES // channels)


def decode(data: bytes) -> tuple[np.ndarray, int]:
    """(fp32 samples [channels, n] in [-1, 1], sample rate), as torchaudio.load has them"""
    x, rate = _with_libsndfile(data) or _with_ffmpeg(data)
    channels, n = x.shape
    if n * RATE > LONGEST * rate:
        raise RecordingError(f"the recording is too long, the limit is {MAX_SECONDS} s")
    if n >= _too_many(rate, channels):
        raise RecordingError(f"the recording is too large, the limit is {MAX_VALUES} samples in all channels together")
    if n * RATE < SHORTEST * rate:
        raise RecordingError("the recording is empty or too short")
    if not (4000 <= rate <= 768000 and -1e6 < x.min() and x.max() < 1e6):  # this finds NaN, too
        raise RecordingError("the recording is corrupt")
    return x, int(rate)


def _with_libsndfile(data: bytes) -> tuple[np.ndarray, int] | None:
    """The usual formats without a codec that takes time: WAV, AIFF and FLAC.  None if it is another one, if the library
    cannot read the file, or if the file states that it is empty, because whoever wrote it could not go back."""
    if not data.startswith((b"RIFF", b"RIFX", b"RF64", b"FORM", b"fLaC")):  # RIFX is big-endian, which FFmpeg overlooks
        return None
    with contextlib.suppress(Exception), sf.SoundFile(io.BytesIO(data)) as f:
        if f.frames:
            most = _too_many(f.samplerate, f.channels)
            if f.subtype == "PCM_16":  # the library would take three times as long for the same numbers
                x = f.read(most, dtype="int16", always_2d=True)
                return np.multiply(x.T, np.float32(2**-15), dtype=np.float32, order="C"), f.samplerate
            return np.ascontiguousarray(f.read(most, dtype="float32", always_2d=True).T), f.samplerate
    return None


class _FFmpeg:
    """FFmpeg's libraries, in one process per recording (see decode.py).  Because it takes 0.1 s to start one, there are
    always enough of them for all recordings of a request, from the first time on that one was needed."""

    SECONDS = 10  # an ordinary recording takes 0.03 s, an unusual one up to a second or two

    def __init__(self):
        self._ready: collections.deque[subprocess.Popen] = collections.deque()
        self._starter = cf.ThreadPoolExecutor(1, "itts-decoders")

    def _start(self) -> subprocess.Popen:
        limits = MAX_SECONDS + 1, MAX_VALUES, 2 * self.SECONDS
        try:
            return subprocess.Popen(
                [sys.executable, "-P", str(Path(__file__).with_name("decode.py")), *map(str, limits)],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                start_new_session=True,  # Ctrl+C is for the service, which still answers the open requests
            )
        except OSError as exc:  # no memory, or too many processes
            raise DecoderLost(f"cannot start a decoder for the recording: {exc.strerror}") from exc

    def _refill(self) -> None:
        while len(self._ready) < AT_ONCE:
            self._ready.append(self._start())

    def _take(self) -> subprocess.Popen:
        with contextlib.suppress(IndexError):
            while (process := self._ready.popleft()).poll() is not None:  # something has killed it
                pass
            return process
        return self._start()

    def __call__(self, data: bytes) -> tuple[np.ndarray, int]:
        try:
            return self._decode(self._take(), data)
        finally:  # not before: while they start, others would take the processor from this one
            self._starter.submit(self._refill)

    def _decode(self, process: subprocess.Popen, data: bytes) -> tuple[np.ndarray, int]:
        with process:
            try:
                samples, message = process.communicate(data, self.SECONDS)
            except subprocess.TimeoutExpired:
                process.kill()
                raise RecordingError("the recording cannot be decoded: it takes too long") from None
        if -process.returncode in FROM_OUTSIDE:
            raise DecoderLost("the decoder of the recording was killed")
        if process.returncode:
            reason = message.decode(errors="replace").strip() or f"the decoder failed ({process.returncode})"
            raise RecordingError(f"the recording cannot be decoded: {reason}")
        if not samples:
            raise RecordingError("the recording is empty")
        rate, channels = struct.unpack("<II", samples[:8])
        return np.frombuffer(samples, np.float32, offset=8).reshape(channels, -1), rate


_with_ffmpeg = _FFmpeg()
