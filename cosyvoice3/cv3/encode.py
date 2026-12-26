"""PCM -> WAV, MP3 or Ogg Opus, in process.

Opus takes 13 ms of CPU time per second of speech at the best quality setting, which is as long as the synthesis itself.
Long clips are therefore encoded in pieces on several cores.  A piece begins at a quiet moment.  Its encoder starts a
little earlier, on the real signal, so that its adaptive state is settled when its packets begin to count, and codes its
first packet without prediction, because the decoder arrives there with the state of the previous piece.  Settings, and
with a single piece also the packets, are those of `ffmpeg -c:a libopus -b:a 32k -application voip -vbr on`.
"""

from __future__ import annotations

import concurrent.futures as cf
import ctypes as C
import ctypes.util
import functools
import io
import os
import struct
import zlib
from pathlib import Path

import av
import numpy as np

RATE, FRAME = 24000, 480  # 20 ms packets
MEDIA_TYPES = {"wav": "audio/wav", "mp3": "audio/mpeg", "opus": "audio/ogg"}
OPUS_BITRATE, MP3_BITRATE = 32000, 64000
WARM_UP = 5  # packets an encoder makes before its own piece
MIN_PIECE = 20  # packets
MIN_FILE = 1000  # bytes; so that a client can take anything shorter for an error
THREADS = max(1, min(12, len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1))
_pool = cf.ThreadPoolExecutor(THREADS, "cv3-encode")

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


class _OpusEncoder:
    def __init__(self):
        error = C.c_int()
        self._lib, self._buffer = _opus(), C.create_string_buffer(1500)
        self._handle = self._lib.opus_encoder_create(RATE, 1, _VOIP, C.byref(error))
        if error.value or not self._handle:
            raise RuntimeError(f"opus_encoder_create: error {error.value}")
        for request, value in (
            (_SET_BITRATE, OPUS_BITRATE),
            (_SET_COMPLEXITY, 10),
            (_SET_VBR, 1),
            (_SET_VBR_CONSTRAINT, 0),
        ):
            self.control(request, value)
        lookahead = C.c_int32()
        self._lib.opus_encoder_ctl(self._handle, _GET_LOOKAHEAD, C.byref(lookahead))
        self.lookahead = lookahead.value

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


def _encode_piece(pcm: np.ndarray, first: int, last: int) -> list[bytes]:
    """Packets first .. last - 1 of the clip."""
    encoder, base = _OpusEncoder(), pcm.ctypes.data
    for i in range(max(0, first - WARM_UP), first):
        encoder(base + 2 * FRAME * i)
    if first:
        encoder.control(_SET_PREDICTION_DISABLED, 1)
    packets = [encoder(base + 2 * FRAME * first)]
    if first:
        encoder.control(_SET_PREDICTION_DISABLED, 0)
    return packets + [encoder(base + 2 * FRAME * i) for i in range(first + 1, last)]


def _cuts(pcm: np.ndarray, pieces: int) -> list[int]:
    """Packet indices that divide the clip at quiet moments.  The longest piece decides how long encoding takes, so no
    piece is more than a fifth longer than the average."""
    frames = pcm.reshape(-1, FRAME).astype(np.float32)
    energy = np.square(frames).sum(1)
    around = np.concatenate([energy[:1], energy[1:] + energy[:-1]])  # of the packets on both sides of a cut
    size, cuts = len(frames) / pieces, [0]
    reach = int(size / 5)
    for k in range(1, pieces):
        low, high = round(k * size) - reach, min(round(k * size), cuts[-1] + int(size)) + reach
        cuts.append(low + int(np.argmin(around[low : high + 1])))
    return cuts + [len(frames)]


def opus_packets(pcm: np.ndarray, threads: int = THREADS) -> tuple[list[bytes], int]:
    """(20 ms packets, samples the decoder has to skip at the start)"""
    lookahead = _OpusEncoder().lookahead
    count = -(-(len(pcm) + lookahead) // FRAME)
    padded = np.zeros(count * FRAME, np.int16)
    padded[: len(pcm)] = pcm
    pieces = max(1, min(threads, count // MIN_PIECE))
    if pieces == 1:
        return _encode_piece(padded, 0, count), lookahead
    cuts = _cuts(padded, pieces)
    return [
        p for part in _pool.map(lambda ab: _encode_piece(padded, *ab), zip(cuts, cuts[1:])) for p in part
    ], lookahead


# ---- Ogg (RFC 3533) with Opus (RFC 7845) ---------------------------------------------------------
_REVERSED = bytes(int(f"{b:08b}"[::-1], 2) for b in range(256))


def _ogg_crc(data: bytes) -> int:
    """CRC-32 with polynomial 0x04c11db7, most significant bit first, start value 0: zlib's CRC in mirror image."""
    mirrored = zlib.crc32(data.translate(_REVERSED), 0xFFFFFFFF) ^ 0xFFFFFFFF
    return int(f"{mirrored:032b}"[::-1], 2)


def _ogg_page(serial: int, sequence: int, granule: int, flags: int, packets: list[bytes]) -> bytes:
    lacing = b"".join(b"\xff" * (len(p) // 255) + bytes([len(p) % 255]) for p in packets)
    head = struct.pack("<4sBBqIII", b"OggS", 0, flags, granule, serial, sequence, 0) + bytes([len(lacing)]) + lacing
    page = head + b"".join(packets)
    return page[:22] + struct.pack("<I", _ogg_crc(page)) + page[26:]


def ogg_opus(packets: list[bytes], skip: int, samples: int) -> bytes:
    """skip and samples at 24 kHz; granule positions count at 48 kHz."""
    serial = int.from_bytes(os.urandom(4), "little")
    head = struct.pack("<8sBBHIhB", b"OpusHead", 1, 1, 2 * skip, RATE, 0, 0)
    padding = bytes(max(0, MIN_FILE - sum(map(len, packets))))  # zeros at this place mean nothing (RFC 7845, 5.2)
    tags = b"OpusTags" + struct.pack("<I", 3) + b"cv3" + struct.pack("<I", 0) + padding
    pages = [_ogg_page(serial, 0, 0, 2, [head]), _ogg_page(serial, 1, 0, 0, [tags])]
    for i in range(0, len(packets), 50):  # one second per page; the last one trims the padding
        last = i + 50 >= len(packets)
        granule = 2 * (skip + samples) if last else 2 * FRAME * (i + 50)
        pages.append(_ogg_page(serial, len(pages), granule, 4 if last else 0, packets[i : i + 50]))
    return b"".join(pages)


# ---- interface -----------------------------------------------------------------------------------
def wav(pcm: np.ndarray, rate: int = RATE) -> bytes:
    data = pcm.astype("<i2").tobytes()
    return (
        struct.pack(
            "<4sI4s4sIHHIIHH4sI",
            b"RIFF",
            36 + len(data),
            b"WAVE",
            b"fmt ",
            16,
            1,
            1,
            rate,
            2 * rate,
            2,
            16,
            b"data",
            len(data),
        )
        + data
    )


def mp3(pcm: np.ndarray) -> bytes:
    out = io.BytesIO()
    with av.open(out, "w", format="mp3") as container:
        stream = container.add_stream("libmp3lame", rate=RATE)
        stream.bit_rate, stream.layout = MP3_BITRATE, "mono"
        frame = av.AudioFrame.from_ndarray(pcm[None], format="s16", layout="mono")
        frame.sample_rate, frame.pts = RATE, 0
        container.mux(stream.encode(frame))
        container.mux(stream.encode(None))
    return out.getvalue()


def opus(pcm: np.ndarray) -> bytes:
    return ogg_opus(*opus_packets(pcm), len(pcm))


def encode(pcm: np.ndarray, fmt: str) -> bytes:
    """int16 mono samples at 24 kHz -> a complete file in one of MEDIA_TYPES."""
    return {"wav": wav, "mp3": mp3, "opus": opus}[fmt](pcm)
