"""HTTP service with the interface of upstream's api_server.py.  Beyond that, it takes recordings by URL and
`response_format`, and asks for a key.  README.md describes it, class Settings the configuration.

As in upstream, a request that cannot succeed is answered with status 500 and {"status": "error", "error": reason}.
What upstream does not have, a full queue or a time limit, gives 503 with the same body: another attempt may succeed.
Requests that access.py refuses do not get so far, and their answer is {"detail": reason}.
"""

from __future__ import annotations

import argparse
import asyncio
import collections
import concurrent.futures as cf
import contextlib
import ctypes
import dataclasses
import functools
import gc
import hashlib
import json
import logging
import os
import re
import socket
import stat
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.exception_handlers import http_exception_handler
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, PlainTextResponse, Response
from starlette.requests import ClientDisconnect

from . import __version__, audio, download, encode
from .access import Authentication, BodyLimits, api_key
from .engine import RULES, SAMPLE_RATE, Engine, RequestError, Unavailable

log = logging.getLogger("indextts.http")
ROOT = Path(__file__).resolve().parents[1]
MiB = 1 << 20


@dataclasses.dataclass(frozen=True)
class Settings:
    """Every field can be set in the environment as INDEXTTS_<NAME>."""

    model_dir: str = str(ROOT / "models" / "IndexTTS-1.5")
    assets_dir: str = str(ROOT / "assets")
    speakers: str = ""  # upstream's assets/speaker.json, for the routes that take the name of a voice
    rules: str = "1.0"  # the version of upstream whose results are reproduced: "1.0" or "master"
    http_host: str = "127.0.0.1"  # 0.0.0.0: also reachable from other computers
    http_port: int = 8010
    http_max_concurrency: int = 16  # requests in the engine
    http_max_pending: int = 64  # requests waiting for that, or for their recordings; more are refused
    http_queue_wait_seconds: float = 120
    http_timeout_seconds: float = 120  # for the synthesis itself
    text_max_chars: int = 5000
    reference_max_bytes: int = 25 * MiB
    references_max: int = 16  # recordings in a request
    opus_bitrate: str = os.environ.get("INDEX_TTS_TRANSPORT_OPUS_BITRATE", "").strip() or "32k"
    gpu_memory_limit_gb: float = 8
    stall_seconds: float = 30  # without any progress the engine counts as hung

    @classmethod
    def from_env(cls, **given) -> Settings:
        """given: what the command line says; it takes precedence"""
        types = {"int": int, "float": float, "str": str}
        for f in dataclasses.fields(cls):
            if f.name not in given and (text := os.environ.get(name := f"INDEXTTS_{f.name.upper()}", "").strip()):
                try:
                    given[f.name] = value = types[f.type](text)
                except ValueError:
                    raise RuntimeError(f"{name}: {text!r} is not a number of type {f.type}") from None
                if f.type != "str" and not (value > 0 or value == 0 and f.name == "http_max_pending"):
                    raise RuntimeError(f"{name}: {text} is too small")
        s = cls(**given)
        try:
            encode.bits(s.opus_bitrate)
        except ValueError as exc:
            raise RuntimeError(f"INDEXTTS_OPUS_BITRATE: {exc}") from None
        if not 0 < s.http_port < 1 << 16:
            raise RuntimeError(f"INDEXTTS_HTTP_PORT: there is no port {s.http_port}")
        if s.rules not in RULES:
            raise RuntimeError(f"INDEXTTS_RULES: {s.rules!r} is none of {', '.join(RULES)}")
        return dataclasses.replace(s, reference_max_bytes=min(64 * MiB, max(MiB, s.reference_max_bytes)))


class Failure(Exception):
    """What a client gets instead of speech"""

    def __init__(self, status: int, reason: str):
        super().__init__(reason)
        self.status = status


def spoken(text: str) -> str:
    """What upstream does with the text on the routes that take the name of a voice"""
    return text.replace("嗯", "EN4").replace("嘿", "HEI1").replace("嗨", "HAI4").replace("哈哈", "HA1HA1")


@dataclasses.dataclass
class Order:
    """A request for speech"""

    text: str
    recordings: list[str]  # paths or URLs
    seed: int | None = None  # None: another one every time
    format: str = "wav"

    def __post_init__(self):
        if not isinstance(self.text, str):
            raise Failure(500, "the text has to be a string")
        if not isinstance(self.recordings, list) or not self.recordings:
            raise Failure(500, "the recordings of the voice have to be a list of paths or URLs that is not empty")
        if not all(isinstance(r, str) for r in self.recordings):
            raise Failure(500, "every recording has to be named by a path or a URL")
        if self.seed is not None:
            try:
                self.seed = int(self.seed)
            except (TypeError, ValueError, OverflowError):
                raise Failure(500, f"the seed is not an integer: {self.seed!r:.100}") from None
        if self.format != "opus":  # everything else is WAV
            self.format = "wav"


# ---- service -------------------------------------------------------------------------------------
class Service:
    def __init__(self, engine: Engine, settings: Settings):
        self.engine, self.settings = engine, settings
        self.bitrate = encode.bits(settings.opus_bitrate)
        encode.opus(np.zeros(encode.RATE, np.int16))  # a library that is missing has to show now
        self.downloads = download.Downloads(settings.reference_max_bytes)
        self.references = download.References(self.downloads)
        # A recording that is hard to decode keeps its thread busy for seconds, even if the client has gone.  Therefore
        # everything else has threads of its own.
        self._preparing = cf.ThreadPoolExecutor(settings.http_max_concurrency, "indextts-prepare")
        self._workers = cf.ThreadPoolExecutor(8, "indextts-http")
        self._slots = asyncio.Semaphore(settings.http_max_concurrency)
        self.admitted = self.active = 0  # requests in the house, and those of them that are in the engine
        self.totals: collections.Counter = collections.Counter()

    def speakers(self) -> dict | list:
        """The content of speaker.json: {name: [recordings, relative to the directory above that of the file]}"""
        path = self.settings.speakers
        return json.loads(Path(path).read_text(encoding="utf-8")) if path and os.path.exists(path) else []

    def recordings_of(self, name) -> list[str]:
        voices = self.speakers()
        if not isinstance(name, str) or name not in voices:
            raise Failure(500, f"there is no voice with the name {name!r:.100}")
        base = Path(self.settings.speakers).resolve().parents[1]
        return [str(base / path) for path in voices[name]]

    async def speak(self, http: Request, make: Callable[[dict], Order]) -> Response:
        """make: what the body asks for"""
        started, order = time.perf_counter(), None
        try:
            try:
                body = await http.json()
            except ValueError as exc:
                raise Failure(500, f"the body is not valid JSON: {exc}") from None
            except ClientDisconnect:
                raise Failure(499, "the client closed the connection") from None
            if not isinstance(body, dict):
                raise Failure(500, "the body has to be a JSON object")
            try:
                order = make(body)
            except KeyError as exc:
                raise Failure(500, f"the field {exc} is missing") from None
            data = await self._unless_disconnected(http, self._make(order))
        except (Exception, asyncio.CancelledError) as exc:
            if isinstance(exc, HTTPException):  # from access.py
                raise
            if isinstance(exc, asyncio.CancelledError):  # the service ends, and the time for open requests is over
                exc = Failure(503, "the service is shutting down")
            status, reason = (exc.status, str(exc)) if isinstance(exc, Failure) else (500, repr(exc))
            if not isinstance(exc, Failure):
                log.exception("unexpected error")
            level = logging.INFO if isinstance(exc, Failure) else logging.WARNING
            log.log(level, "chars=%s: %d %s", order and len(order.text), status, reason)
            return JSONResponse({"status": "error", "error": reason}, status)
        self.totals["request_seconds"] += time.perf_counter() - started
        headers = {"X-Voice-Transport-Format": "opus"} if order.format == "opus" else None
        return Response(data, media_type=encode.MEDIA_TYPES[order.format], headers=headers)

    @staticmethod
    async def _unless_disconnected(http: Request, work) -> bytes:
        async def gone():  # the body has been read: what follows is the end of the connection
            while (await http.receive())["type"] != "http.disconnect":
                pass

        work, watch = asyncio.create_task(work), asyncio.create_task(gone())
        try:
            await asyncio.wait({work, watch}, return_when=asyncio.FIRST_COMPLETED)
            if not work.done():
                raise Failure(499, "the client closed the connection")
            return work.result()
        finally:
            work.cancel()
            watch.cancel()
            del work  # see _make

    async def _load(self, source: str) -> bytes:
        s = self.settings
        if re.match(r"[^/]*:/", source):  # also one that is not valid: the message about a file would contain it
            data = await self.references.get(source)
        else:
            data = await self._run(_read, source, s.reference_max_bytes)
        if not data:
            raise ValueError("the file is empty")
        return data

    async def _recordings(self, sources: list[str]) -> list[bytes]:
        """All at the same time.  The message about one that is unusable says which one it is, but does not contain its
        URL"""
        found = await asyncio.gather(*map(self._load, sources), return_exceptions=True)
        for i, x in enumerate(found):
            if isinstance(x, (ValueError, OSError)):
                raise Failure(500, f"recording {i + 1} cannot be loaded: {x}") from None
            if isinstance(x, download.Unreachable):
                raise Failure(503, f"recording {i + 1} cannot be loaded: {x}") from None
            if isinstance(x, BaseException):
                raise x
        return found

    def _prepare(self, order: Order, recordings: list[bytes], heard: Callable | None):
        keys = self._workers.map(lambda r: hashlib.sha256(r).digest(), recordings)
        voices = [(key, functools.partial(audio.decode, r)) for key, r in zip(keys, recordings)]
        return self.engine.submit(order.text, voices, seed=order.seed, heard=heard)

    async def _make(self, order: Order) -> bytes:
        t0, s = time.perf_counter(), self.settings
        if len(order.text) > s.text_max_chars:
            raise Failure(500, f"the text has more than {s.text_max_chars} characters")
        if len(order.recordings) > s.references_max:
            raise Failure(500, f"there are more than {s.references_max} recordings")
        with self._admitted():
            recordings = await self._recordings(order.recordings)
            t1 = time.perf_counter()
            async with self._slot():
                t2 = time.perf_counter()
                file = encode.OpusFile(self.bitrate) if order.format == "opus" else None
                job = self._preparing.submit(self._prepare, order, recordings, file and file.add)
                try:
                    async with asyncio.timeout(s.http_timeout_seconds):
                        request = await asyncio.wrap_future(job)  # which withdraws the job if this is interrupted
                        pcm, t = await asyncio.wrap_future(request.future), request.times
                except audio.RecordingError as exc:
                    for source in order.recordings:  # it may have been an error page
                        self.references.forget(source)
                    raise Failure(500, str(exc)) from exc
                except RequestError as exc:
                    raise Failure(500, str(exc)) from exc
                except (Unavailable, audio.DecoderLost) as exc:
                    raise Failure(503, str(exc)) from exc
                except TimeoutError as exc:
                    raise Failure(503, "the synthesis takes too long") from exc.with_traceback(None)  # see below
                finally:  # nobody waits any longer; no effect on a request that is done
                    job.add_done_callback(lambda f: f.cancelled() or f.exception() or f.result().future.cancel())
                    # An exception in one of them refers to this frame: a cycle, and the recording would stay in memory.
                    job = request = None
        t3 = time.perf_counter()
        data = await self._run(file.finish if file else functools.partial(encode.wav, pcm))
        t4, seconds = time.perf_counter(), len(pcm) / SAMPLE_RATE
        self.totals["audio_seconds"] += seconds
        log.info(
            "chars=%d recordings=%d audio=%.2fs total=%.0fms "
            "(load %.0f, queue %.0f, prepare %.0f, speech tokens %.0f, render %.0f, encode %.0f)",
            len(order.text),
            len(order.recordings),
            seconds,
            *(
                (b - a) * 1e3
                for a, b in (
                    (t0, t4),
                    (t0, t1),
                    (t1, t2),
                    (t2, t["admit"]),
                    (t["admit"], t["spoken"]),
                    (t["spoken"], t3),
                    (t3, t4),
                )
            ),
        )
        return data

    @contextlib.contextmanager
    def _admitted(self):
        """Refuses a request at once, before anything is done for it, when the house is full."""
        s = self.settings
        if self.admitted >= s.http_max_concurrency + s.http_max_pending:
            raise Failure(503, "the queue is full")
        self.admitted += 1
        try:
            yield
        finally:
            self.admitted -= 1

    @contextlib.asynccontextmanager
    async def _slot(self):
        """A place in the engine; gives up after the maximum wait."""
        try:
            async with asyncio.timeout(self.settings.http_queue_wait_seconds):
                await self._slots.acquire()
        except TimeoutError as exc:
            raise Failure(503, "the request has waited too long") from exc.with_traceback(None)
        self.active += 1
        try:
            yield
        finally:
            self.active -= 1
            self._slots.release()

    @property
    def pending(self) -> int:
        return self.admitted - self.active

    def _run(self, f: Callable, *args) -> asyncio.Future:
        return asyncio.get_running_loop().run_in_executor(self._workers, f, *args)

    def health(self) -> JSONResponse:
        s = self.settings
        if trouble := self.engine.trouble(s.stall_seconds):
            return JSONResponse({"status": "unhealthy", "error": trouble}, 503)
        capacity = dict(
            active=self.active,
            pending=self.pending,
            max_concurrency=s.http_max_concurrency,
            max_pending=s.http_max_pending,
        )
        return JSONResponse(
            {
                "status": "healthy",
                "message": "Service is running",
                "timestamp": time.time(),
                "engine": "itts",
                "version": __version__,
                "capacity": capacity,
            }
        )

    def metrics(self) -> str:
        """Counters since the start, in the Prometheus text format."""
        gauges = {"active": self.active, "pending": self.pending, "gpu_reserved_bytes": torch.cuda.memory_reserved()}
        engine = {f"engine_{k}": v for k, v in dict(self.engine.counters).items()}  # other threads add to it
        return "".join(f"indextts_{k} {v:.10g}\n" for k, v in sorted({**gauges, **engine, **self.totals}.items()))


def _read(path: str, most: int) -> bytes:
    if not stat.S_ISREG(os.stat(path).st_mode):  # reading a pipe could block this thread forever
        raise ValueError("this is not a file")
    with open(path, "rb") as f:
        data = f.read(most + 1)
    if len(data) > most:
        raise ValueError(f"the recording is larger than {most} bytes")
    return data


class Statistics:
    """Counts the answers to POST requests by their status."""

    def __init__(self, app, totals: collections.Counter):
        self.app, self.totals = app, totals

    async def __call__(self, scope, receive, send):
        def count(status: int):
            self.totals[f'requests{{status="{status}"}}'] += 1

        async def counted(message):
            if message["type"] == "http.response.start":
                count(message["status"])
            await send(message)

        if scope.get("method") != "POST":
            return await self.app(scope, receive, send)
        try:
            await self.app(scope, receive, counted)
        except Exception:  # Starlette answers further outside
            count(500)
            raise


def create_app(engine: Engine, settings: Settings) -> FastAPI:
    service = Service(engine, settings)

    @contextlib.asynccontextmanager
    async def lifespan(_):
        with contextlib.closing(service.downloads):
            yield

    app = FastAPI(title="IndexTTS HTTP service", version=__version__, lifespan=lifespan)
    app.state.service = service
    app.add_middleware(
        BodyLimits,
        size=MiB + 12 * settings.text_max_chars,  # JSON may need 12 bytes for a character
        requests=2 * (settings.http_max_concurrency + settings.http_max_pending),
    )
    app.add_middleware(Authentication)
    app.add_middleware(Statistics, totals=service.totals)
    # As in upstream.  Nothing that a browser sends by itself opens the service: the key has to be in a header
    app.add_middleware(
        CORSMiddleware, allow_origins=["*"], allow_credentials=True, allow_methods=["*"], allow_headers=["*"]
    )
    responses = {
        200: {"content": {t: {} for t in encode.MEDIA_TYPES.values()}},
        500: {"content": {"application/json": {}}},
    }
    route = functools.partial(app.post, response_class=Response, responses=responses)

    @app.exception_handler(HTTPException)
    async def failed(http: Request, exc: HTTPException):
        return await http_exception_handler(http, exc)

    @app.get("/health")
    async def health():
        return service.health()

    @app.get("/metrics", response_class=PlainTextResponse)
    async def metrics():
        return service.metrics()

    @app.get("/audio/voices")
    async def voices():
        return service.speakers()

    @route("/tts_url")
    async def tts_url(http: Request):
        """text, audio_paths: paths or URLs of recordings, several to fuse the voices; optional: seed (8),
        response_format"""
        return await service.speak(http, lambda d: Order(d["text"], d["audio_paths"], d.get("seed", 8), _format(d)))

    @route("/tts")
    async def tts(http: Request):
        """text, character: the name of a voice in speaker.json; optional: response_format"""
        return await service.speak(
            http, lambda d: Order(spoken(_text(d["text"])), service.recordings_of(d["character"]), None, _format(d))
        )

    @route("/audio/speech")
    async def speech(http: Request):
        """input, voice: the name of a voice in speaker.json, model: ignored, but required.  Always WAV"""
        return await service.speak(
            http, lambda d: (d["model"], Order(spoken(_text(d["input"])), service.recordings_of(d["voice"])))[1]
        )

    return app


def _format(body: dict) -> str:
    return str(body.get("response_format", "wav")).strip().lower()


def _text(text) -> str:
    if not isinstance(text, str):
        raise Failure(500, "the text has to be a string")
    return text


def http_server(app: FastAPI, **options) -> uvicorn.Server:
    """Idle connections have to outlive those that a proxy in front keeps (cloudflared: 90 s): it would otherwise pick
    one that is just being closed.  h11 is slower than httptools, but limits the size of headers.  Without WebSockets,
    whether or not there is a package for them, every request is an ordinary one, for which access.py is made."""
    limits = dict(timeout_keep_alive=120, timeout_graceful_shutdown=30)
    return uvicorn.Server(uvicorn.Config(app, http="h11", ws="none", access_log=False, **limits | options))


def tidy_up() -> None:
    """What has been loaded stays for good.  Without this, Python's garbage collector would go through all of it now and
    then, and everything would stand still for a quarter of a second.  And glibc would keep nearly 2 GB of memory that
    only the start needed"""
    gc.collect()
    gc.freeze()
    with contextlib.suppress(AttributeError):  # there are other libraries than glibc
        ctypes.CDLL(None).malloc_trim(0)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)  # its lines contain the URLs of recordings with signatures
    # The options of upstream's api_server.py.  What is not given comes from the environment
    options = argparse.ArgumentParser(description="IndexTTS 1.5 over HTTP", argument_default=argparse.SUPPRESS)
    options.add_argument("--host", dest="http_host")
    options.add_argument("--port", dest="http_port", type=int)
    options.add_argument("--model_dir")
    options.add_argument("--gpu_memory_utilization", type=float, help="ignored: the engine takes what it needs")
    given = vars(options.parse_args())
    given.pop("gpu_memory_utilization", None)
    try:
        settings = Settings.from_env(**given)
    except RuntimeError as exc:
        options.error(str(exc))  # ends with status 2: run.sh would try the same settings again in vain
    if not api_key():
        log.warning(
            "all requests are refused: there is no key in VOICE_SERVICE_API_KEY, nor in a readable file with the name "
            "in VOICE_SERVICE_API_KEY_FILE"
        )
    # If another program listens at the port, this shows now and not when everything is loaded.  Connections are refused
    # until the server listens.  Without the third argument, asyncio does not take it for TCP and delays small packets.
    family = socket.AF_INET6 if ":" in settings.http_host else socket.AF_INET
    port = socket.socket(family, socket.SOCK_STREAM, socket.IPPROTO_TCP)
    port.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    port.bind((settings.http_host, settings.http_port))
    sys.setswitchinterval(5e-4)  # the GPU thread must not wait long for the interpreter
    # PyTorch computes on the CPU only during the start.  With a thread for every core that it sees, this takes twice as
    # long in a container that may use just a few of them.
    torch.set_num_threads(min(4, torch.get_num_threads()))
    limit = settings.gpu_memory_limit_gb * 2**30 / torch.cuda.mem_get_info()[1]
    torch.cuda.set_per_process_memory_fraction(min(1.0, limit))
    engine = Engine(settings.model_dir, settings.assets_dir, rules=settings.rules)
    server = http_server(create_app(engine, settings), log_level="info")
    tidy_up()

    def watch():
        """A failed or hung engine cannot recover inside this process: leave, the supervisor starts a new one."""
        while not (trouble := engine.trouble(settings.stall_seconds)):
            time.sleep(1)
        log.critical("giving up: %s", trouble)
        time.sleep(2)  # for the error responses
        os._exit(1)

    threading.Thread(target=watch, daemon=True).start()
    log.info("listening on %s:%d", settings.http_host, settings.http_port)
    server.run([port])
    os._exit(0)  # all requests are done; nothing is gained by tearing down CUDA


if __name__ == "__main__":
    main()
