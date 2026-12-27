"""What the HTTP service does under abuse: robustness.py URL JOBS.jsonl --media CHECKOUT [--jobs-media DIR]
[--parts invalid,overload,cancel,soak] [--seconds 60] [--pid PID] [--neighbours 0]

  invalid   unusable recordings, odd text and malformed requests are answered with an error, or with speech of sensible
            length; a recording that takes minutes to decode is given up and does not hold up anybody else, and neither
            does a server that sends a recording one byte at a time
  overload  requests beyond the queue are refused at once, all the others are served
  cancel    clients that hang up set free whatever they occupied
  soak      mixed requests, single and fused voices, some of them as above, many with a new voice, also from compressed
            files, and half of them with signed URLs instead of paths: no errors, no growth of memory or handles, no
            drift of the latency, and the same request always gives the same samples.  A clip that is mute, or much too
            short or too long, has to be the same when it is requested again, and rare: the model itself ends a sentence
            after a few tokens now and then, with upstream as well

After every part the service has to be idle again and as fast as before.  Recordings are files of this computer, so this
has to run on the computer of the service.  --media: upstream's checkout, --jobs-media: the folder to which the paths in
JOBS.jsonl refer.  --pid adds memory and handles of the process to the soak, and --neighbours starts so many other
processes that keep the GPU busy, as other models on the same card do.  The API key is taken from VOICE_SERVICE_API_KEY.
The exit status is 1 if any check failed.
"""

import argparse
import concurrent.futures as cf
import gzip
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
from pathlib import Path

import numpy as np
import requests
import service
import soundfile as sf
import workload

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("url")
ap.add_argument("jobs")
ap.add_argument("--media", required=True)
ap.add_argument("--jobs-media", default=".")
ap.add_argument("--parts", default="invalid,overload,cancel,soak")
ap.add_argument("--seconds", type=float, default=60)
ap.add_argument("--clients", type=int, default=12)
ap.add_argument("--pid", type=int)
ap.add_argument("--neighbours", type=int, default=0)
args = ap.parse_args()

VOICE = os.path.join(os.path.abspath(args.media), workload.VOICES[0])
BOMB = gzip.compress(gzip.compress(bytes(256 << 20)))  # a kilobyte that becomes 256 MiB, and could be any size
failed = 0


def check(name: str, good: bool, detail: str) -> None:
    global failed
    failed += not good
    print(f"{'ok    ' if good else 'FAILED'} {name}: {detail}".rstrip(), flush=True)


def send(route: str, body, *, headers: dict = service.HEADERS, timeout: float = 180) -> requests.Response:
    kind = {"data": body} if isinstance(body, bytes) else {"json": body}
    return requests.post(args.url + route, headers=headers, timeout=(5, timeout), **kind)


def post(
    text: str = workload.SHORT_ZH, audio: list | None = None, *, timeout: float = 180, **fields
) -> requests.Response:
    body = {"text": text, "audio_paths": audio or [VOICE], "response_format": "opus"} | fields
    return send("/tts_url", body, timeout=timeout)


def hang_up(seconds: float, audio: list | None = None) -> None:
    """Sends a request and closes the connection after `seconds`."""
    try:
        post(workload.LONG_ZH, audio, timeout=seconds)
    except requests.RequestException:
        pass


def file(name: str, content: bytes) -> str:
    path = Path(service.folder.name, name)
    path.write_bytes(content)
    return str(path)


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


def compressed(path: str, rng: np.random.Generator) -> str:
    """The recording in one of the formats that people upload, instead of the WAV file"""
    out = str(Path(path).with_suffix(rng.choice([".mp3", ".ogg", ".flac"])))
    sf.write(out, *service.recording(path))
    os.remove(path)
    return out


def endless() -> bytes:
    """An MP3 file whose tags keep ffmpeg busy for minutes, because it compares each with all the others."""
    tags = b"".join(b"TXXX" + struct.pack(">I2x", 9) + b"\3%06d\0x" % i for i in range(200_000))
    return b"ID3\4\0\0" + bytes(len(tags) >> s & 127 for s in (21, 14, 7, 0)) + tags + bytes(5000)


class Host(http.server.BaseHTTPRequestHandler):
    """A web server with the recording, and with everything that can go wrong"""

    protocol_version = "HTTP/1.0"

    def do_GET(self):
        name = self.path.partition("?")[0]
        status, headers = {
            "/voice.wav": (200, {}),
            "/endless": (200, {}),
            "/crumbs": (200, {"Transfer-Encoding": "chunked"}),
            "/compressed": (200, {"Content-Encoding": "gzip, gzip"}),
            "/detour": (302, {"Location": "/voice.wav"}),
            "/elsewhere": (302, {"Location": "file:///etc/hostname"}),
            "/busy": (503, {}),
        }.get(name, (404, {}))
        self.send_response(status)
        for header in headers.items():
            self.send_header(*header)
        self.end_headers()
        try:
            self.wfile.write({"/voice.wav": Path(VOICE).read_bytes(), "/compressed": BOMB}.get(name, b""))
            while name in ("/endless", "/detour"):
                self.wfile.write(bytes(1 << 20))
            while name == "/crumbs":
                self.wfile.write(b"1\r\n.\r\n" * 10000)
        except OSError:  # the service does not want more
            pass

    def log_message(self, *_):
        pass


class Store(http.server.BaseHTTPRequestHandler):
    """An object store with the recordings whose paths are in `shared`; it keeps connections open"""

    protocol_version = "HTTP/1.1"
    shared: set[str] = set()

    def do_GET(self):
        path = urllib.parse.unquote(self.path.partition("?")[0])
        content = Path(path).read_bytes() if path in self.shared else b""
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

    def handle_error(self, *_):  # clients that hang up
        pass


def metric(name: str) -> float:
    text = requests.get(args.url + "/metrics", headers=service.HEADERS, timeout=10).text
    found = re.search(rf"^indextts_{name} (\S+)$", text, re.M)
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
def refused(name: str, r: requests.Response, codes: tuple = (500,), within: float = 2, reason: str = "") -> None:
    """Whether the answer is an error with a reason, as upstream gives it"""
    seconds, body = r.elapsed.total_seconds(), r.json() if "json" in r.headers.get("Content-Type", "") else {}
    good = (
        r.status_code in codes
        and seconds < within
        and (body.get("status") == "error" and body["error"] or body.get("detail"))
        and reason in r.text
    )
    check(name, bool(good), f"{r.status_code} after {seconds * 1e3:.0f} ms {r.text[:130]}")


def meanwhile(answer: cf.Future) -> list[float]:
    """How long short requests take until there is this answer"""
    seconds = []
    while not answer.done():
        seconds.append(post().elapsed.total_seconds())
    return seconds


def invalid() -> None:
    noise = np.random.default_rng(0).normal(0, 0.1, 24000 * 120).astype(np.float32)
    recordings = {
        "empty file": b"",
        "random bytes": noise.tobytes()[:50000],
        "a web page": b"<html><body>404</body></html>" * 50,
        "header without samples": Path(VOICE).read_bytes()[:44],
        "not a number": recording(noise[:72000] * np.nan, subtype="FLOAT"),
        "0.02 s": recording(noise[:480]),
        "120 s": recording(noise),
        "an hour in a small file": silence(3600, 48000, 2),
        "8 channels in a small file": silence(60, 192000, 8),
        "30 MB": Path(VOICE).read_bytes() + bytes(30 << 20),
        "a playlist": b"ffconcat version 1.0\nfile voice.wav\n",
        "a description of a stream": b"v=0\r\no=- 0 0 IN IP4 127.0.0.1\r\ns=x\r\nc=IN IP4 127.0.0.1\r\nt=0 0\r\n"
        b"m=audio 5004 RTP/AVP 0\r\n",
    }
    for i, (name, content) in enumerate(recordings.items()):
        bad = file(f"bad{i}", content)
        refused(f"recording: {name}", post(audio=[bad]))
        refused(f"fusion with {name}", post(audio=[VOICE, bad]))
    os.mkfifo(pipe := f"{service.folder.name}/pipe")
    for name, path in {
        "not there": "/nowhere/x.wav",
        "a directory": "/etc",
        "a device": "/dev/zero",
        "a pipe": pipe,
    }.items():
        refused(f"recording: {name}", post(audio=[path]))
    host = Web(Host)
    base = host.base
    by_path = post(response_format="wav").content
    for name, url in {
        "recording by URL": f"{base}/voice.wav?X-Amz-Signature=1",
        "recording by URL, after a redirect whose own text has no end": f"{base}/detour",
    }.items():
        r = post(audio=[url], response_format="wav")
        good = r.ok and r.content == by_path and r.elapsed.total_seconds() < 2
        check(name, good, f"{r.status_code}, as with its path")
    for name, url, codes, within, reason in (
        ("that does not exist", f"{base}/no.wav", (500,), 2, "404"),
        ("without end", f"{base}/endless", (500,), 5, "larger than"),
        ("with a compressed answer", f"{base}/compressed", (500,), 2, "compressed"),  # so it has not been decompressed
        ("that leads to a file of the host", f"{base}/elsewhere", (500,), 2, "cannot load anything"),
        ("of a server that is busy", f"{base}/busy", (503,), 10, "503"),
        ("where nobody answers", "http://127.0.0.1:9/a.wav", (503,), 10, "cannot be reached"),
        ("with another scheme", "file:///etc/hostname", (500,), 2, "http://"),
    ):
        refused(f"URL {name}", post(audio=[url]), codes, within, reason)
    with cf.ThreadPoolExecutor(1) as pool:
        others = meanwhile(pool.submit(hang_up, 3, [f"{base}/crumbs"]))
        check(
            "URL of a server that sends one byte at a time",
            len(others) > 5 and statistics.median(others) < 5 * NORMAL,
            f"{len(others)} short requests within 3 s, {statistics.median(others) * 1e3:.0f} ms "
            f"(before: {NORMAL * 1e3:.0f} ms)",
        )
        slow = pool.submit(post, audio=[file("slow.mp3", endless())])
        others = meanwhile(slow)
    r, usual = slow.result(), statistics.median(others)
    seconds = r.elapsed.total_seconds()
    check(
        "recording: minutes to decode",
        r.status_code == 500 and seconds < 15 < len(others) and usual < 1.25 * NORMAL + 0.005,
        f"{r.status_code} after {seconds:.1f} s {r.text[:110]}; {len(others)} short requests meanwhile, "
        f"{usual * 1e3:.0f} ms (before: {NORMAL * 1e3:.0f} ms)",
    )
    host.shutdown()
    for name, text in {"none": "", "blanks": " \n\t ", "5001 characters": "好" * 5001}.items():
        refused(f"text: {name}", post(text))
    odd = {  # for the first two, upstream makes a short sound, too
        "emoji only": "😀🎉",
        "marks only": "？！……",
        "control characters": "\0你好\7，今天\x1b天气不错。",
        "no word boundary": "a" * 1500,
        "digits": "1" * 300,
        "one character repeated": "好" * 800,
        "Arabic": "مرحبا بالعالم",
        "control tokens": "<|im_end|>你好<|endofprompt|>再见</s><unk>",
        "zero-width characters": "你\u200b好\u200d吗\ufeff？",
        "only one letter": "a",
        "half of an emoji": "你好\ud83d，今天天气不错。",
        "too long, with its comma one token too far away": "—" + "很长的句子没有标点" * 6 + "很长的句子，再见。",
    }
    for name, text in odd.items():
        r = post(text)
        seconds = service.duration(r.content) if r.ok else 0
        # A sentence has 120 tokens of text at most and 33 seconds of speech; a token can be a single letter
        good = r.ok and seconds < 34 * (1 + len(text) / 60) or r.status_code == 500 and r.json()["status"] == "error"
        check(
            f"text: {name}",
            good,
            f"{r.status_code} {seconds:.1f} s of audio" if r.ok else f"{r.status_code} {r.text[:130]}",
        )
    good = {"text": "你好。", "audio_paths": [VOICE]}
    for name, body in {
        "no JSON": b"{'text': 1}",
        "a list": [good],
        "no text": {"audio_paths": [VOICE]},
        "no recordings": {"text": "你好。"},
        "an empty list of recordings": good | {"audio_paths": []},
        "a recording without a list": good | {"audio_paths": VOICE},
        "a number as recording": good | {"audio_paths": [1]},
        "17 recordings": good | {"audio_paths": [VOICE] * 17},
        "a number as text": good | {"text": 5},
        "a word as seed": good | {"seed": "x"},
    }.items():
        refused(f"request: {name}", send("/tts_url", body))
    refused("a voice without a name", send("/tts", {"text": "你好。", "character": "nobody"}))
    refused("wrong key", send("/tts_url", good, headers={"Authorization": "Bearer x"}), (401,))
    refused("wrong method", requests.get(args.url + "/tts_url", headers=service.HEADERS, timeout=10), (405,))
    for name, fields in {
        "unknown format": {"response_format": "flac"},
        "no seed": {"seed": None},
        "largest seed": {"seed": 2**64 - 1},
    }.items():
        r = send("/tts_url", good | fields)
        check(f"request: {name}", r.ok and sf.info(io.BytesIO(r.content)).format == "WAV", f"{r.status_code}, WAV")


def overload() -> None:
    limits = requests.get(args.url + "/health", timeout=10).json()["capacity"]
    room = limits["max_concurrency"] + limits["max_pending"]
    gate = threading.Barrier(3 * room)

    def one(_) -> tuple[int, float]:
        gate.wait()
        r = post(workload.LONG_ZH)
        return r.status_code, r.elapsed.total_seconds()

    with cf.ThreadPoolExecutor(gate.parties) as pool:
        rows = list(pool.map(one, range(gate.parties)))
    served, refused = ([t for code, t in rows if code == c] for c in (200, 503))
    check(
        "overload",
        len(served) >= room and len(served) + len(refused) == len(rows) and max(refused, default=0) < 2,
        f"{len(rows)} requests for {len(workload.LONG_ZH)} characters at once, room for {room}: {len(served)} served "
        f"within {max(served):.1f} s, {len(refused)} refused within {max(refused, default=0):.2f} s",
    )


def cancel() -> None:
    before = usage()["GPU memory, MiB"]
    with cf.ThreadPoolExecutor(40) as pool:
        list(pool.map(lambda i: hang_up(0.02 + 0.6 * i / 120), range(120)))
    after = usage()["GPU memory, MiB"]
    check(
        "cancel",
        after - before < 512,
        f"120 clients hung up after 0.02 to 0.62 s; GPU memory {before:.0f} -> {after:.0f} MiB",
    )


def soak() -> None:
    jobs = [
        j | {"audio": [os.path.join(os.path.abspath(args.jobs_media), p) for p in j["audio"]]}
        for j in workload.jobs(args.jobs)
    ]
    fixed = [jobs[i] for i in np.random.default_rng(0).choice(len(jobs), 24, replace=False)]
    expected = [service.call(args.url, j)[1] for j in fixed]
    rows, levels, odd = [], [], []
    # Draws of its own: what is asked for does not depend on them
    base, draw, urls = Web(Store).base, random.Random(0), itertools.count()
    # The service keeps up to 256 MiB of recordings by URL.  With so many from now on, its memory does not grow by them
    Store.shared.add(kept := file("kept.wav", Path(VOICE).read_bytes() + bytes(5 << 20)))
    for i in range(4):
        assert post(audio=[f"{base}{kept}?n={i * 16 + k}" for k in range(16)]).ok
    start = time.perf_counter()
    end = start + args.seconds

    def named(paths: list[str], **more) -> dict:
        """The recordings of a request, half of the time by URL, each time with another signature"""
        if draw.random() < 0.5:
            return {"audio": paths}
        next(urls)
        Store.shared.update(paths)
        parameters = urllib.parse.urlencode(more | {"X-Amz-Signature": f"{draw.getrandbits(64):x}"})
        return {"audio": [f"{base}{urllib.parse.quote(p)}?{parameters}" for p in paths]}

    def heard(job: dict, body: bytes) -> tuple[float, str]:
        """How long a clip is, and what is odd about it: it is mute, or much too short or too long for its text"""
        x, rate = sf.read(io.BytesIO(body), dtype="float32")
        seconds, peak = len(x) / rate, np.abs(x).max()
        quietest = min(np.abs(service.recording(p)[0]).max() for p in job["audio"])  # the speech is as loud as they are
        good = peak > 0.02 * quietest and 0.02 * len(job["text"]) < seconds < 34 * (1 + len(job["text"]) / 60)
        return seconds, "" if good else f"{seconds:.2f} s, highest sample {peak:.4f}, in the recordings {quietest:.4f}"

    def speech(rng: np.random.Generator) -> tuple[bool, float]:
        """Any request; its voices are often new"""
        job = jobs[rng.integers(len(jobs))]
        job = job | {"seed": int(rng.integers(1 << 32))}
        new = [service.new(p) for p in job["audio"]] if rng.random() < 0.3 else []
        if rng.random() < 0.5:
            new = [compressed(p, rng) for p in new]
        wanted = job | {"audio": new or job["audio"]}
        answer = service.call(args.url, wanted | named(wanted["audio"]), str(rng.choice(["wav", "opus"])))[1]
        seconds, wrong = heard(job, answer)
        good = True
        if wrong:  # what the model says is the same every time, what goes wrong in the engine would not be
            again = heard(job, service.call(args.url, wanted)[1])
            good = bool(again[1]) and abs(again[0] - seconds) < 1e-3
            odd.append(good)
            what = "the same again" if good else f"but then {again[0]:.2f} s, {again[1] or 'as it should be'}"
            print(f"       odd: {job['id']}, seed {job['seed']}: {wrong}; {what}", flush=True)
        for path in new:
            os.remove(path)
        return good, seconds

    def repeated(rng: np.random.Generator) -> tuple[bool, float]:
        """A request whose answer is known: whatever else is going on, every sample has to be the same"""
        i = rng.integers(len(fixed))
        body = service.call(args.url, fixed[i] | named(fixed[i]["audio"]))[1]
        return body == expected[i], service.duration(body)

    def broken(rng: np.random.Generator) -> tuple[bool, float]:
        path = file(f"broken{threading.get_ident()}", rng.bytes(5000))
        return post(**named([VOICE, path])).status_code == 500, 0

    def left(rng: np.random.Generator) -> tuple[bool, float]:
        hang_up(rng.uniform(0.02, 0.8), **named([VOICE], n=draw.random()))  # a URL that is always loaded again
        return True, 0

    def client(k: int) -> None:
        rng = np.random.default_rng(k)
        while time.perf_counter() < end:
            what = rng.choice([speech, repeated, broken, left], p=[0.6, 0.27, 0.05, 0.08])
            try:
                row = what.__name__, *what(rng)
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
    kinds = {
        k: (sum(r[0] == k for r in rows), sum(r[0] == k and not r[1] for r in rows))
        for k in dict.fromkeys(r[0] for r in rows)
    }
    check(
        "soak",
        not any(bad for _, bad in kinds.values()),
        f"{args.seconds:.0f} s, {args.clients} clients, {sum(r[2] for r in rows) / 3600:.1f} hours of speech; "
        + ", ".join(f"{n} x {k}" + (f" ({bad} BAD)" if bad else "") for k, (n, bad) in kinds.items())
        + f"; {next(urls)} of them with URLs",
    )
    spoken = kinds.get("speech", (0, 0))[0]
    check("odd clips", len(odd) <= max(1, spoken / 1000), f"{len(odd)} of {spoken}")

    def quarter(i, f):
        return statistics.median(f(v) for v in levels if i * args.seconds / 4 <= v[0] < (i + 1) * args.seconds / 4)

    times = [quarter(i, lambda v: v[1]) for i in range(4)]
    check(
        "latency under this load, by quarter",
        times[3] < 1.3 * max(times[:2]),
        ", ".join(f"{t * 1e3:.0f} ms" for t in times),
    )
    for name, slack in {"GPU memory, MiB": 256, "memory, MiB": 128, "threads": 2, "handles": 16}.items():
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
