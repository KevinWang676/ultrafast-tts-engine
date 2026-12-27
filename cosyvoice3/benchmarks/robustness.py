"""What the HTTP service does under abuse: robustness.py URL CHECKOUT JOBS.jsonl [--parts invalid,overload,cancel,soak]
[--seconds 60] [--pid PID] [--neighbours 0]

  invalid   broken audio, odd text and impossible parameters are answered with 4xx, or with speech of sensible length;
            a recording that takes minutes to decode is given up and does not hold up anybody else
  overload  requests beyond the queue are refused at once, all the others are served
  cancel    clients that hang up set free whatever they occupied
  soak      mixed requests, some of them as above, many with a new voice, and half of them with a signed URL instead of
            the recording: no errors, no growth of memory or handles, no drift of the latency; clips without audible
            speech only where the engine has given up a segment (README.md, Failed segments)

After every part the service has to be idle again and as fast as before.  This has to run on the host of the service.
--pid adds memory and handles of its process to the soak, and --neighbours starts so many other processes that keep the
GPU busy, as other models on the same card do.  The API key is taken from VOICE_SERVICE_API_KEY.  The exit status is 1
if any check failed.
"""

import argparse
import concurrent.futures as cf
import functools
import http.server
import io
import itertools
import os
import random
import re
import statistics
import struct
import subprocess
import sys
import threading
import time
import urllib.parse
import uuid
from pathlib import Path

import numpy as np
import requests
import service
import soundfile as sf
import workload

ap = argparse.ArgumentParser()
for name in ("url", "checkout", "jobs"):
    ap.add_argument(name)
ap.add_argument("--parts", default="invalid,overload,cancel,soak")
ap.add_argument("--seconds", type=float, default=60)
ap.add_argument("--clients", type=int, default=12)
ap.add_argument("--pid", type=int)
ap.add_argument("--neighbours", type=int, default=0)
args = ap.parse_args()

ZERO_SHOT = "/tts_zeroshot_file"
SHORT, _, _, _, LONG = workload.cases(args.checkout)
VOICE = service.known(sf.read(SHORT["audio"]))
failed = 0


def check(name: str, good: bool, detail: str) -> None:
    global failed
    failed += not good
    print(f"{'ok    ' if good else 'FAILED'} {name}: {detail}".rstrip(), flush=True)


def post(
    text: str = SHORT["text"],
    audio: bytes | None = VOICE,
    *,
    route: str = ZERO_SHOT,
    headers: dict = service.HEADERS,
    timeout: float = 180,
    **fields,
) -> requests.Response:
    fields = {"tts_text": text, "prompt_text": SHORT["prompt_text"], "response_format": "opus"} | fields
    return requests.post(
        args.url + route,
        data=fields,
        files=None if audio is None else {"prompt_audio": ("prompt.wav", audio)},
        headers=headers,
        timeout=(5, timeout),
    )


def hang_up(seconds: float, text: str) -> None:
    """Sends a request and closes the connection after `seconds`."""
    try:
        post(text, timeout=seconds, request_id="")  # without an id nobody could ask for the result again
    except requests.RequestException:
        pass


def recording(samples: np.ndarray, rate: int = 24000, subtype: str = "PCM_16") -> bytes:
    out = io.BytesIO()
    sf.write(out, samples, rate, format="WAV", subtype=subtype)
    return out.getvalue()


def silence(seconds: int, rate: int, channels: int) -> bytes:
    """A small file that needs a lot of memory when it is decoded: an hour in stereo 1.4 GB."""
    out, second = io.BytesIO(), np.zeros((rate, channels), np.float32)
    with sf.SoundFile(out, "w", rate, channels, format="FLAC") as f:
        for _ in range(seconds):
            f.write(second)
    return out.getvalue()


def endless() -> bytes:
    """An MP3 file whose tags keep ffmpeg busy for minutes, because it compares each with all the others."""
    tags = b"".join(b"TXXX" + struct.pack(">I2x", 9) + b"\3%06d\0x" % i for i in range(200_000))
    return b"ID3\4\0\0" + bytes(len(tags) >> s & 127 for s in (21, 14, 7, 0)) + tags + bytes(5000)


class Store(http.server.BaseHTTPRequestHandler):
    """An object store with the recordings in `kept`; it keeps connections open"""

    protocol_version = "HTTP/1.1"
    kept: dict[str, bytes] = {}

    def do_GET(self):
        content = self.kept.get(urllib.parse.unquote(self.path.partition("?")[0]), b"")
        time.sleep(random.uniform(0, 0.05))  # as if it was further away
        self.send_response(200 if content else 404)
        self.send_header("Content-Length", str(len(content)))
        self.end_headers()
        self.wfile.write(content)

    def log_message(self, *_):
        pass


class Web(http.server.ThreadingHTTPServer):
    """A server in threads of its own.  Clients do not wait for a place in its queue: many come at the same time"""

    request_queue_size, daemon_threads = 128, True

    def __init__(self, handler: type):
        super().__init__(("127.0.0.1", 0), handler)
        self.base = f"http://127.0.0.1:{self.server_port}"
        threading.Thread(target=self.serve_forever, daemon=True).start()


def metric(name: str) -> float:
    text = requests.get(args.url + "/metrics", headers=service.HEADERS, timeout=10).text
    found = re.search(rf"^cosyvoice_{name} (\S+)$", text, re.M)
    return float(found[1]) if found else 0.0


def usage() -> dict[str, float]:
    out = {"GPU memory, MiB": metric("gpu_reserved_bytes") / 2**20}
    if args.pid:
        status = Path(f"/proc/{args.pid}/status").read_text()
        out |= {
            "memory, MiB": int(re.search(r"RssAnon:\s+(\d+)", status)[1]) / 1024,
            "threads": int(re.search(r"Threads:\s+(\d+)", status)[1]),
            "handles": len(os.listdir(f"/proc/{args.pid}/fd")),
        }
    return out


def pace() -> float:
    """Median latency of a short request, seconds."""
    return statistics.median(post().elapsed.total_seconds() for _ in range(15))


def busy() -> bool:
    state = requests.get(args.url + "/health", timeout=10).json()["capacity"]
    return state["active"] + state["pending"] > 0


def recovered(part: str) -> None:
    start = time.perf_counter()
    while busy() and time.perf_counter() < start + 30:
        time.sleep(0.02)
    idle, now = time.perf_counter() - start, pace()
    check(
        f"{part}, afterwards",
        idle < 3 and now < 1.25 * NORMAL + 0.005,
        f"idle after {idle:.2f} s, short request {now * 1e3:.0f} ms (before: {NORMAL * 1e3:.0f} ms)",
    )


# ---- parts ---------------------------------------------------------------------------------------
def invalid() -> None:
    noise = np.random.default_rng(0).normal(0, 0.1, 24000 * 40).astype(np.float32)
    recordings = {
        "empty file": b"",
        "random bytes": noise.tobytes()[:50000],
        "a web page": b"<html><body>404</body></html>" * 50,
        "header without samples": VOICE[:44],
        "silence": recording(noise[:72000] * 0),
        "not a number": recording(noise[:72000] * np.nan, subtype="FLOAT"),
        "0.05 s": recording(noise[:1200]),
        "40 s": recording(noise),
        "an hour in a small file": silence(3600, 48000, 2),
        "8 channels in a small file": silence(29, 192000, 8),
        "30 MB": VOICE + bytes(30 << 20),
        "a playlist with a file of the host": b"ffconcat version 1.0\nfile '/etc/hostname'\n",
        "a description of a stream": b"v=0\r\no=- 0 0 IN IP4 127.0.0.1\r\ns=x\r\nc=IN IP4 127.0.0.1\r\nt=0 0\r\n"
        b"m=audio 5004 RTP/AVP 0\r\n",
    }
    for name, audio in recordings.items():
        r = post(audio=audio)
        seconds = r.elapsed.total_seconds()
        check(
            f"recording: {name}",
            r.status_code in (400, 413) and seconds < 2,
            f"{r.status_code} after {seconds * 1e3:.0f} ms {r.text[:110]}",
        )
    with cf.ThreadPoolExecutor(1) as pool:
        answer, others = pool.submit(post, audio=endless()), []
        while not answer.done():
            others.append(post().elapsed.total_seconds())
    r, meanwhile = answer.result(), statistics.median(others)
    seconds = r.elapsed.total_seconds()
    check(
        "recording: minutes to decode",
        r.status_code == 400 and seconds < 15 < len(others) and meanwhile < 1.25 * NORMAL + 0.005,
        f"{r.status_code} after {seconds:.1f} s {r.text[:110]}; {len(others)} short requests meanwhile, "
        f"{meanwhile * 1e3:.0f} ms (before: {NORMAL * 1e3:.0f} ms)",
    )
    for name, text in {
        "none": "",
        "blanks": " \n\t ",
        "emoji only": "😀🎉",
        "marks only": "？！……",
        "5001 characters": "好" * 5001,
    }.items():
        r = post(text)
        check(f"text: {name}", r.status_code in (400, 422), f"{r.status_code} {r.text[:110]}")
    odd = {
        "control characters": "\0你好\7，今天\x1b天气不错。",
        "no word boundary": "a" * 1500,
        "digits": "1" * 300,
        "one character repeated": "好" * 800,
        "Arabic": "مرحبا بالعالم",
        "control tokens": "<|im_end|>你好<|endofprompt|>再见",
        "zero-width characters": "你\u200b好\u200d吗\ufeff？",
        "only one letter": "a",
    }
    for name, text in odd.items():
        r = post(text)
        seconds = service.duration(r.content) if r.status_code == 200 else 0
        check(
            f"text: {name}",
            r.status_code == 200 and seconds <= 0.8 * len(text.encode()) + 1 or r.status_code == 400,
            f"{r.status_code} {seconds:.1f} s of audio" if seconds else f"{r.status_code} {r.text[:110]}",
        )
    for name, value in {"0": "0", "-1": "-1", "nan": "nan", "inf": "inf", "1e9": "1e9", "a word": "fast"}.items():
        r = post(speed=value)
        check(f"speed: {name}", r.status_code in (400, 422), f"{r.status_code} {r.text[:110]}")
    for name, r, codes in (
        ("unknown format", post(response_format="flac"), (422,)),
        ("no recording", post(audio=None), (422,)),
        ("wrong key", post(headers={"Authorization": "Bearer x"}), (401,)),
        ("wrong method", requests.get(args.url + ZERO_SHOT, headers=service.HEADERS, timeout=10), (405,)),
        ("path as request_id", post(request_id="../../../tmp/x"), (200,)),
        *(
            (
                f"recording at {u}",
                requests.post(
                    args.url + "/tts_zeroshot",
                    json=dict(tts_text="你好", prompt_text="你好", prompt_audio_url=u),
                    headers=service.HEADERS,
                    timeout=60,
                ),
                (400,),
            )
            for u in ("http://127.0.0.1:9/a.wav", "file:///etc/passwd", "/etc/passwd")
        ),
    ):
        check(name, r.status_code in codes, f"{r.status_code} {r.text[:110] if r.status_code != 200 else ''}")


def overload() -> None:
    limits = requests.get(args.url + "/health", timeout=10).json()["capacity"]
    room = limits["max_concurrency"] + limits["max_pending"]
    gate = threading.Barrier(3 * room)

    def one(_) -> tuple[int, float]:
        gate.wait()
        r = post(LONG["text"])
        return r.status_code, r.elapsed.total_seconds()

    with cf.ThreadPoolExecutor(gate.parties) as pool:
        rows = list(pool.map(one, range(gate.parties)))
    served, refused = ([t for code, t in rows if code == c] for c in (200, 503))
    check(
        "overload",
        len(served) >= room and len(served) + len(refused) == len(rows) and max(refused, default=0) < 2,
        f"{len(rows)} requests for {len(LONG['text'])} characters at once, room for {room}: {len(served)} served "
        f"within {max(served, default=0):.1f} s, {len(refused)} refused within {max(refused, default=0):.2f} s",
    )


def cancel() -> None:
    before = usage()["GPU memory, MiB"]
    with cf.ThreadPoolExecutor(40) as pool:
        list(pool.map(lambda i: hang_up(0.02 + 0.6 * i / 120, LONG["text"]), range(120)))
    after = usage()["GPU memory, MiB"]
    check(
        "cancel",
        after - before < 512,
        f"120 clients hung up after 0.02 to 0.62 s; GPU memory {before:.0f} -> {after:.0f} MiB",
    )


def soak() -> None:
    jobs, rows, levels, given_up = workload.jobs(args.jobs), [], [], metric("engine_segments_failed")
    # Draws of its own: what is asked for does not depend on them
    base, draw, urls = Web(Store).base, random.Random(0), itertools.count()

    def signed(name: str, audio: bytes) -> str:
        """The URL of a recording, each time with another signature"""
        Store.kept[name] = audio
        return f"{base}{urllib.parse.quote(name)}?X-Amz-Signature={draw.getrandbits(64):x}"

    # The service keeps up to 256 MiB of recordings by URL.  With so many from now on, its memory does not grow by them
    with cf.ThreadPoolExecutor(8) as pool:
        padded = VOICE + bytes(5 << 20)
        list(pool.map(lambda i: service.call(args.url, SHORT, signed("/padded.wav", padded) + f"&n={i}"), range(52)))
    start = time.perf_counter()
    end = start + args.seconds

    @functools.cache
    def voice(path: str) -> tuple[bytes, float]:
        """The file and its highest sample."""
        with open(path, "rb") as f:
            return f.read(), np.abs(sf.read(path)[0]).max()

    def speech(rng: np.random.Generator) -> tuple[str, bool, float]:
        job, fmt = jobs[rng.integers(len(jobs))], ("wav", "mp3", "opus")[rng.integers(3)]
        speed = float(rng.choice([0.5, 0.8, 1, 1, 1, 1.3, 2]))
        audio, peak = voice(job["audio"])
        name, new = "/" + job["audio"].lstrip("/"), rng.random() < 0.3
        if new:
            name, audio = f"/{uuid.uuid4().hex}.wav", service.new(sf.read(job["audio"]))
        source = audio
        if draw.random() < 0.5:
            next(urls)
            source = signed(name, audio)
        _, body = service.call(args.url, job, source, fmt, speed)  # raises if the answer is not 200
        if new:
            Store.kept.pop(name, None)
        x, rate = sf.read(io.BytesIO(body), dtype="float32")
        seconds, least, most = len(x) / rate, 0.02 * len(job["text"]), 60 + 0.8 * len(job["text"].encode())
        good = rate in (24000, 48000) and np.abs(x).max() > peak / 8 and least < seconds * speed < most
        if not good:
            level = f"highest sample {np.abs(x).max():.4f}, in the recording {peak:.4f}"
            print(f"       bad: {job['id']} as {fmt} at speed {speed:g}: {seconds:.1f} s, {level}", flush=True)
        return "speech", good, seconds

    def twice(rng: np.random.Generator) -> tuple[str, bool, float]:
        same = uuid.uuid4().hex
        with cf.ThreadPoolExecutor(2) as pool:
            a, b = pool.map(lambda _: post(request_id=same, response_format="wav"), range(2))
        return (
            "same request twice",
            a.status_code == b.status_code == 200 and a.content == b.content,
            2 * service.duration(a.content),
        )

    def broken(rng: np.random.Generator) -> tuple[str, bool, float]:
        return "broken recording", post(audio=rng.bytes(5000)).status_code == 400, 0

    def leave(rng: np.random.Generator) -> tuple[str, bool, float]:
        hang_up(rng.uniform(0.02, 0.8), LONG["text"])
        return "hung up", True, 0

    def client(k: int) -> None:
        rng = np.random.default_rng(k)
        while time.perf_counter() < end:
            what = rng.choice([speech, twice, broken, leave], p=[0.84, 0.04, 0.04, 0.08])
            try:
                row = what(rng)
            except Exception as exc:  # noqa: BLE001 - every failure is a result here
                row = f"{what.__name__}: {type(exc).__name__} {exc}"[:200], False, 0
            rows.append(row)

    def observe() -> None:
        while (now := time.perf_counter()) < end:
            r = post()
            levels.append((now - start, r.elapsed.total_seconds() if r.ok else np.inf, usage()))
            time.sleep(max(0, args.seconds / 400))

    with cf.ThreadPoolExecutor(args.clients + 1) as pool:
        for f in [pool.submit(client, k) for k in range(args.clients)] + [pool.submit(observe)]:
            f.result()
    given_up = metric("engine_segments_failed") - given_up
    kinds = {
        k: (sum(r[0] == k for r in rows), sum(r[0] == k and not r[1] for r in rows))
        for k in dict.fromkeys(r[0] for r in rows)
    }
    check(
        "soak",
        all(bad <= (given_up if k == "speech" else 0) for k, (_, bad) in kinds.items()),
        f"{args.seconds:.0f} s, {args.clients} clients, {sum(r[2] for r in rows) / 3600:.1f} hours of speech; "
        + ", ".join(f"{n} x {k}" + (f" ({bad} BAD)" if bad else "") for k, (n, bad) in kinds.items())
        + f"; {next(urls)} of the first with URLs; segments that the engine has given up: {given_up:.0f}",
    )

    def quarter(i, f):
        return statistics.median(f(v) for v in levels if i * args.seconds / 4 <= v[0] < (i + 1) * args.seconds / 4)

    times = [quarter(i, lambda v: v[1]) for i in range(4)]
    check(
        "latency under this load, by quarter",
        times[3] < 1.3 * max(times[:2]),
        ", ".join(f"{t * 1e3:.0f} ms" for t in times),
    )
    # The thread pools of the service start another thread when all they have are busy, which can happen late.
    for name, slack in {"GPU memory, MiB": 256, "memory, MiB": 128, "threads": 8, "handles": 16}.items():
        if name in levels[0][2]:
            values = [quarter(i, lambda v, name=name: v[2][name]) for i in range(4)]
            check(
                f"{name}, by quarter",
                values[3] - values[1] <= slack,
                ", ".join(f"{v:.0f}" for v in values) + f"; highest {max(v[2][name] for v in levels):.0f}",
            )


BUSY = "import torch; a = torch.randn(4096, 4096, device='cuda') / 4096\nwhile True: a @ a"
neighbours = [subprocess.Popen([sys.executable, "-c", BUSY]) for _ in range(args.neighbours)]
try:
    if neighbours:
        time.sleep(15)  # until they are at work
        print(f"{len(neighbours)} other processes keep the GPU busy")
    pace()
    NORMAL = pace()
    for part in args.parts.split(","):
        {"invalid": invalid, "overload": overload, "cancel": cancel, "soak": soak}[part]()
        recovered(part)
finally:
    for p in neighbours:
        p.kill()
print("all checks passed" if not failed else f"{failed} checks FAILED")
sys.exit(failed > 0)
