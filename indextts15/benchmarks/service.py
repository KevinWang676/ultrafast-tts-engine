"""The HTTP service as an application uses it: latency, throughput, and speech for the quality evaluation.  Upstream's
server and the engine's have the same interface, so this program measures both.

  service.py speed URL OUT.json --media CHECKOUT [--formats wav,opus] [--voices new,known] [--repeats 12]
      one request at a time.  --media: upstream's checkout, for its recordings
  service.py load URL OUT.json --media CHECKOUT [--formats opus] [--voices new] [--clients 1,4,16] [--seconds 15]
      closed loop: every client sends its next request as soon as it has the answer to the one before
  service.py speak URL[,URL...] OUT_DIR --jobs JOBS.jsonl [--rounds 0,1] [--clients 1]
      every server gets so many requests at a time

A "new" voice is a copy of the recording with some faint noise behind it, which no cache can know.  Recordings are given
as paths, so the server has to run on this computer.  The API key is taken from VOICE_SERVICE_API_KEY.  Times are
wall-clock times of the whole HTTP exchange.
"""

import argparse
import functools
import io
import itertools
import json
import os
import queue
import statistics
import tempfile
import threading
import time

import numpy as np
import requests
import soundfile as sf
import workload

HEADERS = {"Authorization": f"Bearer {os.environ.get('VOICE_SERVICE_API_KEY', '')}"}
local, count, folder = threading.local(), itertools.count(), tempfile.TemporaryDirectory()


@functools.cache
def recording(path: str) -> tuple[np.ndarray, int]:
    return sf.read(path, dtype="float32")


def new(path: str) -> str:
    """A voice that no cache can know, also of another length: up to half a second of faint noise follows"""
    (samples, rate), rng = recording(path), np.random.default_rng()
    noise = rng.uniform(-1e-4, 1e-4, (rng.integers(1, rate // 2), *samples.shape[1:])).astype(np.float32)
    out = f"{folder.name}/{next(count)}.wav"
    sf.write(out, np.concatenate([samples, noise]), rate, subtype="FLOAT")
    return out


def call(url: str, job: dict, encoding: str = "wav") -> tuple[float, bytes]:
    if not hasattr(local, "session"):
        local.session = requests.Session()
    body = {"text": job["text"], "audio_paths": job["audio"], "seed": job["seed"], "response_format": encoding}
    t = time.perf_counter()
    r = local.session.post(url + "/tts_url", json=body, headers=HEADERS, timeout=600)
    seconds = time.perf_counter() - t
    if r.status_code != 200:
        raise RuntimeError(f"{job['id']}: {r.status_code} {r.text[-500:]}")
    if (r.headers.get("X-Voice-Transport-Format") == "opus") != (encoding == "opus"):
        raise RuntimeError(f"{job['id']}: not in the format {encoding}")
    return seconds, r.content


def duration(body: bytes) -> float:
    return sf.info(io.BytesIO(body)).duration


def prepared(media: str, case: str, number: int, voice: str) -> dict:
    job = workload.request(case, number)
    paths = [os.path.join(os.path.abspath(media), p) for p in job["audio"]]
    return job | {"audio": [new(p) for p in paths] if voice == "new" else paths}


def speed(args) -> dict:
    rows = []
    for i in range(3):
        for case in workload.MIX:
            call(
                args.url,
                prepared(args.media, case, i, "new"),
                args.formats.split(",")[i % len(args.formats.split(","))],
            )
    for encoding in args.formats.split(","):
        for voice in args.voices.split(","):
            for case in args.cases.split(",") if args.cases else workload.CASES:
                part = []
                for i in range(args.repeats):
                    job = prepared(args.media, case, i, voice)
                    if voice == "known":  # another text, so that nothing but the voice can be known
                        call(args.url, job | {"text": workload.SHORT_ZH, "seed": 1})
                    seconds, body = call(args.url, job, encoding)
                    part.append(
                        dict(
                            id=case,
                            number=i,
                            encoding=encoding,
                            voice=voice,
                            seconds=round(seconds, 6),
                            audio=duration(body),
                        )
                    )
                ms = [r["seconds"] * 1e3 for r in part]
                speech = statistics.mean(r["audio"] for r in part)
                print(
                    f"{case:10s} {encoding:4s} {voice:5s} voice: median {statistics.median(ms):7.1f} ms, "
                    f"{min(ms):7.1f} to {max(ms):7.1f}, for {speech:5.2f} s of speech",
                    flush=True,
                )
                rows += part
    return {"latency": rows}


def load(args) -> dict:
    out = []
    for encoding, voice in itertools.product(args.formats.split(","), args.voices.split(",")):
        for clients in map(int, args.clients.split(",")):
            rows, numbers = [], itertools.count()
            ready: queue.Queue = queue.Queue(maxsize=64)  # writing the recordings takes time, too
            stop = time.perf_counter() + args.seconds

            def write(ready=ready, voice=voice, stop=stop) -> None:
                for i in itertools.count():
                    job = prepared(args.media, workload.MIX[i % 4], i // 4, voice) | {"seed": 1000 + i}
                    while time.perf_counter() < stop:
                        try:
                            ready.put(job, timeout=0.2)
                            break
                        except queue.Full:
                            pass
                    else:
                        return

            def client(ready=ready, rows=rows, encoding=encoding, stop=stop, numbers=numbers) -> None:
                while time.perf_counter() < stop:
                    try:
                        job = ready.get(timeout=0.2)
                    except queue.Empty:
                        continue
                    seconds, body = call(args.url, job, encoding)
                    rows.append((seconds, body, time.perf_counter()))
                    next(numbers)

            threads = [threading.Thread(target=f) for f in [write, *[client] * clients]]
            start = time.perf_counter()
            for t in threads:
                t.start()
            for t in threads:
                t.join()
            wall, seconds = max(r[2] for r in rows) - start, np.array([r[0] for r in rows])
            result = dict(
                clients=clients,
                encoding=encoding,
                voice=voice,
                requests=len(rows),
                wall=wall,
                audio=sum(duration(r[1]) for r in rows),
                p50=float(np.quantile(seconds, 0.5)),
                p95=float(np.quantile(seconds, 0.95)),
                max=float(seconds.max()),
            )
            out.append(result)
            print(
                f"{clients:3d} clients, {encoding}, {voice} voices: {len(rows) / wall:6.2f} requests/s, "
                f"{result['audio'] / wall:6.1f} x real time, latency p50 {result['p50'] * 1e3:.0f} "
                f"p95 {result['p95'] * 1e3:.0f} max {result['max'] * 1e3:.0f} ms",
                flush=True,
            )
    return {"load": out}


def speak(args) -> None:
    os.makedirs(args.out, exist_ok=True)
    todo: queue.SimpleQueue = queue.SimpleQueue()
    for r in map(int, args.rounds.split(",")):
        for job in workload.jobs(args.jobs):
            path = f"{args.out}/{job['id']}.{r}.wav"
            if not os.path.exists(path):
                audio = [os.path.join(os.path.abspath(args.media or "."), p) for p in job["audio"]]
                todo.put((path, job | {"audio": audio, "seed": job["seed"] + 100000 * r}))
    total, failed, start = todo.qsize(), [], time.perf_counter()

    def client(url: str) -> None:
        while True:
            try:
                path, job = todo.get_nowait()
            except queue.Empty:
                return
            try:
                body = call(url, job)[1]
            except RuntimeError as exc:
                failed.append(str(exc))
                continue
            with open(path + ".tmp", "wb") as f:
                f.write(body)
            os.replace(path + ".tmp", path)

    threads = [
        threading.Thread(target=client, args=(u,)) for u in args.url.split(",") for _ in range(int(args.clients))
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    print(f"{total} requests in {time.perf_counter() - start:.0f} s, {len(failed)} failed", *failed[:10], sep="\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    for name in ("speed", "load", "speak"):
        p = sub.add_parser(name)
        p.add_argument("url")
        p.add_argument("out")
        p.add_argument("--media")
        p.add_argument("--formats", default="wav,opus" if name == "speed" else "opus")
        p.add_argument("--voices", default="new,known" if name == "speed" else "new")
        p.add_argument("--cases", default="")
        p.add_argument("--repeats", type=int, default=12)
        p.add_argument("--clients", default="1" if name == "speak" else "1,4,16")
        p.add_argument("--seconds", type=float, default=15)
        p.add_argument("--jobs")
        p.add_argument("--rounds", default="0")
    args = ap.parse_args()
    result = globals()[args.command](args)
    if result:
        with open(args.out, "w") as f:
            json.dump(result, f, indent=1)
