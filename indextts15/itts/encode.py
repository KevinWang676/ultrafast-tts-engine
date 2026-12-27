"""PCM -> WAV or Ogg Opus, in process.

Opus takes 13 ms of CPU time per second of speech at the best quality setting, which is longer than the synthesis
itself.  Clips are therefore encoded in pieces on several cores, and those of long texts while later sentences are still
being synthesised.  A piece begins at a quiet moment.  Its encoder starts a little earlier, on the real signal, so that
its adaptive state is settled when its packets begin to count, and codes its first packet without prediction, because
the decoder arrives there with the state of the previous piece.  Settings, and with a single piece also the packets, are
those of `ffmpeg -c:a libopus -b:a 32k -application voip -vbr on`.
"""

from __future__ import annotations

import concurrent.futures as cf
import ctypes as C
import ctypes.util
import functools
import os
import struct
import zlib
from pathlib import Path

import av
import numpy as np

RATE, FRAME = 24000, 480  # 20 ms packets
MEDIA_TYPES = {"wav": "audio/wav", "opus": "audio/ogg"}
WARM_UP = 5  # packets an encoder makes before its own piece
MIN_PIECE = 20  # packets
MIN_FILE = 1000  # bytes; so that a client can take anything shorter for an error
CORES = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1
THREADS = max(1, min(20, CORES))  # with more of them the warm-up of the encoders costs more than they bring
_pool = cf.ThreadPoolExecutor(THREADS, "itts-encode")

# opus_defines.h
_VOIP = 2048
_SET_BITRATE, _SET_VBR, _SET_COMPLEXITY, _SET_VBR_CONSTRAINT = 4002, 4006, 4010, 4020
_GET_LOOKAHEAD, _SET_PREDICTION_DISABLED = 4027, 4046


@functools.cache
def _opus() -> C.CDLL:
    """The library PyAV brings along, or else the system's."""
    packages = Path(av.__file__).parents[1]
    bundled = [*packages.glob("av.libs/libopus*"), *packages.glob("av/.dylibs/libopus*")]  # Linux, macOS
    path = str(bundled[0]) if bundled else ctypes.util.find_library("opus")
    if not path:
        raise RuntimeError("libopus not found")
    lib = C.CDLL(path)
    lib.opus_encoder_create.restype = C.c_void_p
    lib.opus_encoder_create.argtypes = [C.c_int32, C.c_int, C.c_int, C.POINTER(C.c_int)]
    lib.opus_encoder_ctl.argtypes = [C.c_void_p, C.c_int]  # and one more: some platforms pass variable ones differently
    lib.opus_encode.argtypes = [C.c_void_p, C.c_void_p, C.c_int, C.c_void_p, C.c_int32]
    lib.opus_encoder_destroy.argtypes = [C.c_void_p]
    lib.opus_encoder_destroy.restype = None
    return lib


class _Encoder:
    def __init__(self, bitrate: int):
        error = C.c_int()
        self._lib, self._buffer = _opus(), C.create_string_buffer(1500)
        self._handle = self._lib.opus_encoder_create(RATE, 1, _VOIP, C.byref(error))
        if error.value or not self._handle:
            raise RuntimeError(f"opus_encoder_create: error {error.value}")
        for request, value in ((_SET_BITRATE, bitrate), (_SET_COMPLEXITY, 10), (_SET_VBR, 1), (_SET_VBR_CONSTRAINT, 0)):
            self.control(request, value)

    @property
    def lookahead(self) -> int:
        value = C.c_int32()
        self._lib.opus_encoder_ctl(self._handle, _GET_LOOKAHEAD, C.byref(value))
        return value.value

    def control(self, request: int, value: int) -> None:
        if error := self._lib.opus_encoder_ctl(self._handle, request, C.c_int32(value)):
            raise RuntimeError(f"opus_encoder_ctl({request}, {value}): error {error}")

    def __call__(self, address: int) -> bytes:
        n = self._lib.opus_encode(self._handle, address, FRAME, self._buffer, len(self._buffer))
        if n < 0:
            raise RuntimeError(f"opus_encode: error {n}")
        return self._buffer.raw[:n]

    def __del__(self):
        if getattr(self, "_handle", None):
            self._lib.opus_encoder_destroy(self._handle)


def _piece(pcm: np.ndarray, first: int, last: int, bitrate: int) -> list[bytes]:
    """Packets first .. last - 1 of the samples `pcm`.  If there are any before `first`, the piece continues them."""
    encoder, base = _Encoder(bitrate), pcm.ctypes.data
    for i in range(max(0, first - WARM_UP), first):
        encoder(base + 2 * FRAME * i)
    if first:
        encoder.control(_SET_PREDICTION_DISABLED, 1)
    packets = [encoder(base + 2 * FRAME * first)]
    if first:
        encoder.control(_SET_PREDICTION_DISABLED, 0)
    return packets + [encoder(base + 2 * FRAME * i) for i in range(first + 1, last)]


def _around(pcm: np.ndarray) -> np.ndarray:
    """For every packet, how loud it is together with the one before: the lower, the better for a cut in front of it"""
    energy = np.square(pcm.reshape(-1, FRAME).astype(np.float32)).sum(1)
    return np.concatenate([energy[:1], energy[1:] + energy[:-1]])


def _cuts(around: np.ndarray, pieces: int) -> list[int]:
    """Packet indices that divide the clip at quiet moments.  The longest piece decides how long encoding takes, so no
    piece is more than a fifth longer than the average."""
    size, cuts = len(around) / pieces, [0]
    reach = int(size / 5)
    for k in range(1, pieces):
        low, high = round(k * size) - reach, min(round(k * size), cuts[-1] + int(size)) + reach
        cuts.append(low + int(np.argmin(around[low : high + 1])))
    return cuts + [len(around)]


class OpusFile:
    """An Ogg Opus file of a clip whose parts become known one after another: `add` them, then call `finish`."""

    LOOK_BACK = 25  # packets among which the end of what is encoded early is looked for

    def __init__(self, bitrate: int = 32000, threads: int = THREADS):
        self.bitrate, self.threads = bitrate, threads
        self.parts: list[np.ndarray] = []  # samples from the packet `first` on
        self.first = self.done = self.samples = 0  # packets below `done` are encoded or being encoded
        self.pieces: list[cf.Future] = []

    def _encode(self, pcm: np.ndarray, start: int, last: int) -> None:
        """Submits the packets start ... last - 1 of the samples `pcm`"""
        pieces = max(1, min(self.threads, (last - start) // MIN_PIECE))
        cuts = _cuts(_around(pcm[start * FRAME : last * FRAME]), pieces)
        self.pieces += [_pool.submit(_piece, pcm, start + a, start + b, self.bitrate) for a, b in zip(cuts, cuts[1:])]

    def add(self, pcm: np.ndarray) -> None:
        """The next samples, int16.  What is long enough is encoded at once"""
        self.parts.append(pcm)
        self.samples += len(pcm)
        ready = self.samples // FRAME - self.done
        if ready < 2 * MIN_PIECE + self.LOOK_BACK:
            return
        have = np.concatenate(self.parts)
        start = self.done - self.first
        around = _around(have[(start + ready - self.LOOK_BACK) * FRAME : (start + ready) * FRAME])
        last = start + ready - self.LOOK_BACK + 1 + int(np.argmin(around[1:]))
        self._encode(have, start, last)
        keep = max(0, last - WARM_UP)
        self.parts = [have[keep * FRAME :]]
        self.first, self.done = self.first + keep, self.first + last

    def finish(self) -> bytes:
        lookahead = _Encoder(self.bitrate).lookahead
        count = -(-(self.samples + lookahead) // FRAME)
        rest = np.zeros((count - self.first) * FRAME, np.int16)
        if self.parts:
            have = np.concatenate(self.parts)
            rest[: len(have)] = have
        if count > self.done:
            self._encode(rest, self.done - self.first, count - self.first)
        return _ogg([p for piece in self.pieces for p in piece.result()], lookahead, self.samples)


# ---- Ogg (RFC 3533) with Opus (RFC 7845) ---------------------------------------------------------
_REVERSED = bytes(int(f"{b:08b}"[::-1], 2) for b in range(256))


def _crc(data: bytes) -> int:
    """CRC-32 with polynomial 0x04c11db7, most significant bit first, start value 0: zlib's CRC in mirror image."""
    mirrored = zlib.crc32(data.translate(_REVERSED), 0xFFFFFFFF) ^ 0xFFFFFFFF
    return int(f"{mirrored:032b}"[::-1], 2)


def _page(serial: int, sequence: int, granule: int, flags: int, packets: list[bytes]) -> bytes:
    lacing = b"".join(b"\xff" * (len(p) // 255) + bytes([len(p) % 255]) for p in packets)
    head = struct.pack("<4sBBqIII", b"OggS", 0, flags, granule, serial, sequence, 0) + bytes([len(lacing)]) + lacing
    page = head + b"".join(packets)
    return page[:22] + struct.pack("<I", _crc(page)) + page[26:]


def _ogg(packets: list[bytes], skip: int, samples: int) -> bytes:
    """skip: samples that the decoder drops at the start.  It and `samples` count at 24 kHz, granule positions at 48
    kHz."""
    serial = int.from_bytes(os.urandom(4), "little")
    head = struct.pack("<8sBBHIhB", b"OpusHead", 1, 1, 2 * skip, RATE, 0, 0)
    padding = bytes(max(0, MIN_FILE - sum(map(len, packets))))  # zeros at this place mean nothing (RFC 7845, 5.2)
    tags = b"OpusTags" + struct.pack("<I", 4) + b"itts" + struct.pack("<I", 0) + padding
    pages = [_page(serial, 0, 0, 2, [head]), _page(serial, 1, 0, 0, [tags])]
    for i in range(0, len(packets), 50):  # one second per page; the last one trims the padding
        last = i + 50 >= len(packets)
        granule = 2 * (skip + samples) if last else 2 * FRAME * (i + 50)
        pages.append(_page(serial, len(pages), granule, 4 if last else 0, packets[i : i + 50]))
    return b"".join(pages)


# ---- interface -----------------------------------------------------------------------------------
def wav(pcm: np.ndarray, rate: int = RATE) -> bytes:
    """What soundfile.write makes of the same samples (int16, mono)"""
    data = pcm.astype("<i2").tobytes()
    head = struct.pack("<4sI4s", b"RIFF", 36 + len(data), b"WAVE")
    head += struct.pack("<4sIHHIIHH", b"fmt ", 16, 1, 1, rate, 2 * rate, 2, 16) + struct.pack(
        "<4sI", b"data", len(data)
    )
    return head + data


def opus(pcm: np.ndarray, bitrate: int = 32000, threads: int = THREADS) -> bytes:
    file = OpusFile(bitrate, threads)
    file.parts, file.samples = [pcm], len(pcm)
    return file.finish()


def bits(text: str) -> int:
    """32k -> 32000, as ffmpeg reads it"""
    text = text.strip().lower()
    value = float(text[:-1]) * 1000 if text.endswith("k") else float(text)
    if not 500 <= value <= 512000:
        raise ValueError(f"libopus has no bit rate of {text}")
    return int(value)
