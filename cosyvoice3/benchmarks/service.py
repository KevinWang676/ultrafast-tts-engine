"""The HTTP service as an application uses it: latency, throughput, and speech for the quality evaluation.

  service.py speed URL CHECKOUT OUT.json [--jobs JOBS.jsonl --sample 40] [--repeats 20]
      one request at a time
  service.py load URL CHECKOUT OUT.json [--clients 1,2,4,8,16,32] [--seconds 10] [--known]
      closed loop: every client sends its next request at once, with a new voice or always with the same one (--known)
  service.py speak URL OUT_DIR --jobs JOBS.jsonl [--rounds 4]

The API key is taken from VOICE_SERVICE_API_KEY.  Times are wall-clock times of the whole HTTP exchange, upload and
transport encoding included.
"""

import argparse
import concurrent.futures as cf
import io
import json
import os
import statistics
import threading
import time
import uuid

import numpy as np
import requests
import soundfile as sf
import workload

ROUTES = dict(zero_shot="/tts_zeroshot_file", instruct="/tts_instruct2_file", cross_lingual="/tts_crosslingual_file")
HEADERS = {"Authorization": f"Bearer {os.environ.get('VOICE_SERVICE_API_KEY', '')}"}
local = threading.local()


def known(recording: tuple[np.ndarray, int]) -> bytes:
    """recording: what soundfile.read returns, samples between -1 and 1 and their rate"""
    out = io.BytesIO()
    sf.write(out, *recording, format="WAV", subtype="PCM_16")
    return out.getvalue()


def new(recording: tuple[np.ndarray, int]) -> bytes:
    """A voice that no cache can know, also of another length: up to half a second of faint noise follows."""
    (samples, rate), rng = recording, np.random.default_rng()
    noise = rng.uniform(-1e-4, 1e-4, (rng.integers(1, rate // 2), *samples.shape[1:]))
    return known((np.concatenate([samples, noise]), rate))


def call(url: str, job: dict, audio: bytes | str, encoding: str = "wav", speed: float = 1.0) -> tuple[float, bytes]:
    """audio: the recording of the voice, or its URL"""
    if not hasattr(local, "session"):
        local.session = requests.Session()
    data = {"tts_text": job["text"], "speed": speed, "response_format": encoding, "request_id": uuid.uuid4().hex}
    if job["mode"] == "cross_lingual":  # like upstream.py; a text with instructions is not normalised, on either side
        data["tts_text"] = workload.SYSTEM + job["text"]
    else:
        data["prompt_text" if job["mode"] == "zero_shot" else "instruct_text"] = job["prompt_text"]
    route = url + ROUTES[job["mode"]]
    if isinstance(audio, str):
        route, body = route.removesuffix("_file"), dict(json=data | {"prompt_audio_url": audio})
    else:
        body = dict(data=data, files={"prompt_audio": ("prompt.wav", audio, "audio/wav")})
    t = time.perf_counter()
    r = local.session.post(route, **body, headers=HEADERS, timeout=180)
    seconds = time.perf_counter() - t
    if r.status_code != 200:
        raise RuntimeError(f"{job['id']}: {r.status_code} {r.text[:300]}")
    return seconds, r.content


def duration(body: bytes) -> float:
    return sf.info(io.BytesIO(body)).duration


def speed(args) -> dict:
    rows, cases = [], workload.cases(args.checkout)
    more = workload.sample(args.jobs, args.sample) if args.jobs else []
    files = {j["audio"]: sf.read(j["audio"]) for j in cases + more}
    for j in cases * 2:
        call(args.url, j, new(files[j["audio"]]))
    for encoding in ("wav", "opus"):
        for voice, recording in (("cold", new), ("cached", known)):
            for j in cases * args.repeats + more * 3:
                audio = files[j["audio"]]
                if voice == "cached" and j in more:
                    call(args.url, j, known(audio))
                seconds, body = call(args.url, j, recording(audio), encoding)
                rows.append(
                    dict(id=j["id"], encoding=encoding, voice=voice, seconds=round(seconds, 5), audio=duration(body))
                )
            for name in workload.CASES:
                part = [r for r in rows if (r["id"], r["encoding"], r["voice"]) == (name, encoding, voice)]
                ms = [r["seconds"] * 1e3 for r in part]
                print(
                    f"{name:9s} {encoding:4s} {voice:6s} voice: median {statistics.median(ms):6.1f} ms, "
                    f"max {max(ms):6.1f} ms for {statistics.median(r['audio'] for r in part):5.2f} s of audio",
                    flush=True,
                )
    return {"latency": rows}


def load(args) -> dict:
    jobs = [c for c in workload.cases(args.checkout) if c["id"] in workload.MIX]
    audio, out = sf.read(jobs[0]["audio"]), []
    for clients in map(int, args.clients.split(",")):
        rows, stop, start = [], time.perf_counter() + args.seconds, time.perf_counter()

        def client(k: int, rows=rows, stop=stop) -> None:
            i = k
            while time.perf_counter() < stop:
                seconds, body = call(args.url, jobs[i % len(jobs)], (known if args.known else new)(audio), "opus")
                rows.append((seconds, duration(body)))
                i += 1

        with cf.ThreadPoolExecutor(clients) as pool:
            for f in [pool.submit(client, k) for k in range(clients)]:
                f.result()
        wall, lat = time.perf_counter() - start, np.array([r[0] for r in rows])
        out.append(
            dict(
                clients=clients,
                requests=len(rows),
                wall=wall,
                audio=sum(r[1] for r in rows),
                p50=float(np.quantile(lat, 0.5)),
                p95=float(np.quantile(lat, 0.95)),
                max=float(lat.max()),
            )
        )
        o = out[-1]
        print(
            f"{clients:3d} clients: {o['audio'] / wall:6.1f} x real time, {len(rows) / wall:5.1f} requests/s, "
            f"latency p50 {o['p50'] * 1e3:.0f} p95 {o['p95'] * 1e3:.0f} max {o['max'] * 1e3:.0f} ms",
            flush=True,
        )
    return {"load": out, "voices": "known voice" if args.known else "new voices"}


def speak(args) -> None:
    os.makedirs(args.out, exist_ok=True)

    def one(job: dict, round_: int) -> None:
        with open(job["audio"], "rb") as f:  # unchanged, as upstream gets it, too
            body = call(args.url, job, f.read())[1]
        with open(f"{args.out}/{job['id']}.{round_}.wav", "wb") as f:
            f.write(body)

    with cf.ThreadPoolExecutor(8) as pool:
        for f in [pool.submit(one, j, k) for k in range(args.rounds) for j in workload.jobs(args.jobs)]:
            f.result()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="command", required=True)
    for name in ("speed", "load", "speak"):
        p = sub.add_parser(name)
        p.add_argument("url")
        if name != "speak":
            p.add_argument("checkout")
        p.add_argument("out")
        p.add_argument("--jobs")
        p.add_argument("--sample", type=int, default=40)
        p.add_argument("--repeats", type=int, default=20)
        p.add_argument("--clients", default="1,2,4,8,16,32")
        p.add_argument("--seconds", type=float, default=10)
        p.add_argument("--known", action="store_true")
        p.add_argument("--rounds", type=int, default=4)
    args = ap.parse_args()
    result = globals()[args.command](args)
    if result:
        with open(args.out, "w") as f:
            json.dump(result, f, indent=1)
