"""Decodes a recording with FFmpeg's libraries: file on stdin, samples on stdout.

    python -P decode.py SECONDS SAMPLES CPU_SECONDS

This is a program of its own, because a file of a few kilobytes can keep a decoder busy for minutes or make it ask for
gigabytes, and because an error in one of the many decoders must not end the engine.  prompt.py starts it.  It cannot
use the rest of the package, which would load PyTorch.

Decoding ends after SECONDS of audio or SAMPLES of all channels together.  The output begins with the sample rate and
the number of channels (unsigned 32-bit integers); then come the interleaved samples in fp32.  It is empty if the
recording is.  If something went wrong, the exit code is not 0, and stderr says why.
"""

from __future__ import annotations

import contextlib
import io
import os
import resource
import struct
import sys
from collections.abc import Iterator

import av

ADDRESS_SPACE = 2 << 30  # bytes; ordinary files need 0.2 GiB


def limit(kind: int, value: int) -> None:
    hard = resource.getrlimit(kind)[1]
    if hard == resource.RLIM_INFINITY or hard > value:
        resource.setrlimit(kind, (value, value))


def decoded(box: av.container.InputContainer) -> Iterator[av.AudioFrame]:
    """The first track for which there is a decoder.  Like the ffmpeg program, this skips damaged packets, and if the
    file cannot be read to the end, it makes do with what came before."""
    track = next((s for s in box.streams.audio if s.codec_context), None)
    if track is None:
        raise ValueError("the file has no audio track that can be decoded")
    track.codec_context.thread_count = 1
    with contextlib.suppress(av.FFmpegError):
        for packet in box.demux(track):
            with contextlib.suppress(av.FFmpegError):
                yield from packet.decode()


def uniform(frames: Iterator[av.AudioFrame]) -> Iterator[av.AudioFrame]:
    """The frames as packed fp32, with the channels and the sample rate of the first one.  Both can change on the way,
    for example in a file that was joined from several.  The option keeps the level when channels are mixed."""
    kind = target = convert = None
    for frame in frames:
        previous, kind = kind, (frame.format.name, frame.layout.name, frame.sample_rate)
        if kind != previous:
            if convert:
                yield from convert.resample(None)
            convert = av.AudioResampler("flt", *(target or kind[1:]), options={"rematrix_maxval": "1"}, threads=1)
        try:
            converted = convert.resample(frame)
        except av.FFmpegError:  # a damaged packet can turn into a frame with, say, 28 channels
            kind = convert = None
            continue
        target = target or kind[1:]
        yield from converted
    if convert:
        yield from convert.resample(None)


def main() -> None:
    seconds, samples, cpu_seconds = map(int, sys.argv[1:])
    limit(resource.RLIMIT_CORE, 0)
    limit(resource.RLIMIT_CPU, cpu_seconds)  # nobody else would stop this process if the engine died
    if sys.platform == "linux":
        limit(resource.RLIMIT_AS, ADDRESS_SPACE)
    data, out, left = sys.stdin.buffer.read(), sys.stdout.buffer, None
    # The option forbids playlists and the like, which would make the library open other files or the network.
    with av.open(io.BytesIO(data), metadata_errors="ignore", container_options={"protocol_whitelist": "none"}) as box:
        for frame in uniform(decoded(box)):
            channels = frame.layout.nb_channels
            if left is None:
                out.write(struct.pack("<II", frame.sample_rate, channels))
                left = min(seconds * frame.sample_rate, samples // channels)
            out.write(memoryview(frame.planes[0])[: 4 * channels * frame.samples])
            left -= frame.samples
            if left <= 0:
                break
    out.flush()


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        sys.exit(str(exc)[:500] or type(exc).__name__)
    os._exit(0)  # the interpreter would spend another 10 ms on cleaning up, and the engine is waiting
