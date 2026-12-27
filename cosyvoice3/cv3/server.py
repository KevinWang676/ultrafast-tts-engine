"""HTTP service.  README.md describes the interface, class Settings the configuration.

Clients can rely on this: an error 400 is final, 503 may pass, and a second attempt with the same request_id gets the
result of the first one, whether that is finished or still being made.
"""

from __future__ import annotations

import asyncio
import collections
import concurrent.futures as cf
import contextlib
import dataclasses
import functools
import logging
import os
import socket
import sys
import threading
import time
from collections.abc import Callable
from fractions import Fraction
from pathlib import Path
from typing import Annotated, Literal

import numpy as np
import torch
import uvicorn
from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.exception_handlers import http_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, PlainTextResponse, Response
from pydantic import BaseModel, Field
from starlette.exceptions import HTTPException as AnyHTTPException  # FastAPI's is a kind of it

from . import __version__, encode, storage
from .access import Authentication, BodyLimits, api_key
from .engine import SAMPLE_RATE, Engine, RequestError, Unavailable
from .prompt import PromptError, decode_audio

log = logging.getLogger("cv3.http")
ROOT = Path(__file__).resolve().parents[1]
MiB = 1 << 20


@dataclasses.dataclass(frozen=True)
class Settings:
    """Every field can be set in the environment as COSYVOICE_<NAME>."""

    model_dir: str = str(ROOT / "models" / "Fun-CosyVoice3-0.5B-2512")
    assets_dir: str = str(ROOT / "assets")
    http_host: str = "127.0.0.1"  # 0.0.0.0: also reachable from other computers
    http_port: int = 8001
    http_max_concurrency: int = 16  # requests in the engine
    http_max_pending: int = 32  # requests waiting for that, or for their recording; more are refused
    http_queue_wait_seconds: float = 120
    http_timeout_seconds: float = 120  # for the synthesis itself
    text_max_chars: int = 5000
    prompt_audio_max_bytes: int = 25 * MiB
    prompt_sample_rate: int = 0  # 16000 discards everything above 8 kHz, as the servers in upstream's repository do
    result_cache_dir: str = "~/.cache/cosyvoice3-engine/results"
    result_cache_ttl_seconds: float = 900
    result_cache_max_files: int = 1024
    result_cache_max_bytes: int = 512 * MiB
    parallel_segments: int = 32  # texts are split into segments; each needs 33 MB for its attention cache
    attempts: int = 3  # for a segment that is mute or has no end, which happens in the model; 1: like upstream
    gpu_memory_limit_gb: float = 10
    stall_seconds: float = 30  # without any progress the engine counts as hung

    @classmethod
    def from_env(cls) -> Settings:
        types, given = {"int": int, "float": float, "str": str}, {}
        for f in dataclasses.fields(cls):
            if text := os.environ.get(name := f"COSYVOICE_{f.name.upper()}", "").strip():
                try:
                    given[f.name] = value = types[f.type](text)
                except ValueError:
                    raise RuntimeError(f"{name}: {text!r} is not a number of type {f.type}") from None
                may_be_zero = f.name in ("http_max_pending", "prompt_sample_rate")
                if f.type != "str" and not (value > 0 or value == 0 and may_be_zero):
                    raise RuntimeError(f"{name}: {text} is too small")
        s = cls(**given)
        return dataclasses.replace(s, prompt_audio_max_bytes=min(64 * MiB, max(MiB, s.prompt_audio_max_bytes)))


# ---- requests ------------------------------------------------------------------------------------
Format = Literal["wav", "mp3", "opus"]
Text = Annotated[str, Field(min_length=1)]  # like in forms, where an empty text counts as missing


class Common(BaseModel):
    """What all requests have in common, except for the recording."""

    tts_text: Text
    speed: float = 1.0
    request_id: str | None = None
    response_format: Format = "wav"


class ZeroShotRequest(Common):
    prompt_text: Text
    prompt_audio_url: str


class Instruct2Request(Common):
    instruct_text: Text
    prompt_audio_url: str


class CrossLingualRequest(Common):
    prompt_audio_url: str


async def _from_form(
    tts_text: Annotated[str, Form()],
    speed: Annotated[float, Form()] = 1.0,
    request_id: Annotated[str | None, Form()] = None,
    response_format: Annotated[Format, Form()] = "wav",
) -> Common:
    return Common(tts_text=tts_text, speed=speed, request_id=request_id, response_format=response_format)


CommonForm = Annotated[Common, Depends(_from_form)]
FormText = Annotated[str, Form()]
Recording = Annotated[UploadFile, File()]


def _resampled(audio: bytes, rate: int) -> bytes:
    from scipy.signal import resample_poly

    x, original = decode_audio(audio)
    ratio = Fraction(rate, original).limit_denominator(1000)  # exact for all usual rates; the filter grows with it
    if ratio != 1:
        x = resample_poly(x, ratio.numerator, ratio.denominator).astype(np.float32)
    return encode.wav((x.clip(-1, 1) * 32767).astype(np.int16), rate)


# ---- service -------------------------------------------------------------------------------------
class Service:
    def __init__(self, engine: Engine, settings: Settings):
        self.engine, self.settings = engine, settings
        for fmt in encode.MEDIA_TYPES:  # a library that is missing has to show now, and not with the first request
            encode.encode(np.zeros(encode.RATE, np.int16), fmt)
        self.downloads = storage.Downloads(settings.prompt_audio_max_bytes)
        self.references = storage.References(self.downloads)
        self.results = storage.Results(
            settings.result_cache_dir,
            seconds=settings.result_cache_ttl_seconds,
            max_files=settings.result_cache_max_files,
            max_bytes=settings.result_cache_max_bytes,
        )
        self._flights: dict[str, asyncio.Future] = {}
        # A recording that is hard to decode keeps its thread busy for seconds, even if the client has gone.  Therefore
        # everything else has threads of its own.
        self._preparing = cf.ThreadPoolExecutor(settings.http_max_concurrency, "cv3-prepare")
        self._workers = cf.ThreadPoolExecutor(8, "cv3-http")
        self._slots = asyncio.Semaphore(settings.http_max_concurrency)
        self.admitted = self.active = 0  # requests in the house, and those of them that are in the engine
        self.totals: collections.Counter = collections.Counter()

    async def speak(self, http: Request, mode: str, r: Common, audio: bytes | str, prompt_text: str = "") -> Response:
        """audio: content or URL of the reference recording."""
        started = time.perf_counter()
        make = functools.partial(self._make, mode, r, audio, prompt_text)
        voice = storage.unsigned(audio) if isinstance(audio, str) else audio
        try:
            key = r.request_id and await self._run(
                storage.fingerprint, r.request_id, mode, r.tts_text, prompt_text, voice, r.speed, r.response_format
            )
            if not key:  # nothing that a second attempt could refer to
                data, state = await self._unless_disconnected(http, make()), "BYPASS"
            else:
                data, state = await self._once(key, make)
        except (Exception, asyncio.CancelledError) as exc:
            if isinstance(exc, asyncio.CancelledError):  # the service ends, and the time for open requests is over
                exc = HTTPException(503, "the service is shutting down")
            status, reason = (exc.status_code, exc.detail) if isinstance(exc, HTTPException) else (500, repr(exc))
            level = logging.INFO if status < 500 else logging.WARNING
            log.log(level, "id=%.130r mode=%s chars=%d: %d %s", r.request_id, mode, len(r.tts_text), status, reason)
            raise exc
        self.totals["request_seconds"] += time.perf_counter() - started
        return Response(
            data,
            media_type=encode.MEDIA_TYPES[r.response_format],
            headers={"X-CosyVoice-Cache": state, "X-CosyVoice-Transport-Format": r.response_format},
        )

    async def _once(self, key: str, make: Callable) -> tuple[bytes, str]:
        """Requests with the same key share one synthesis.  It goes on when they disconnect: they will ask again."""
        if key in self._flights:
            return (await asyncio.shield(self._flights[key]))[0], "HIT"

        async def fly() -> tuple[bytes, str]:
            """From the look into the cache until the new entry is there, everybody else waits for this flight."""
            stored = None
            try:
                if data := await self._run(self.results.get, key):
                    return data, "HIT"
                data = await make()
                stored = self._run(self.results.put, key, data)
                return data, "MISS"
            finally:
                if stored is None:
                    del self._flights[key]
                else:
                    stored.add_done_callback(lambda _: self._flights.pop(key))

        self._flights[key] = asyncio.create_task(fly())
        self._flights[key].add_done_callback(lambda f: f.cancelled() or f.exception())  # nobody may be left to look
        return await asyncio.shield(self._flights[key])

    @staticmethod
    async def _unless_disconnected(http: Request, work) -> bytes:
        async def gone():  # the body has been read: what follows is the end of the connection
            while (await http.receive())["type"] != "http.disconnect":
                pass

        work, watch = asyncio.create_task(work), asyncio.create_task(gone())
        try:
            await asyncio.wait({work, watch}, return_when=asyncio.FIRST_COMPLETED)
            if not work.done():
                raise HTTPException(499, "client closed the connection")
            return work.result()
        finally:
            work.cancel()
            watch.cancel()
            del work  # see _make

    def _prepare(self, mode: str, r: Common, audio: bytes, prompt_text: str):
        if rate := self.settings.prompt_sample_rate:
            audio = _resampled(audio, rate)
        return self.engine.submit(r.tts_text, audio, mode=mode, prompt_text=prompt_text, speed=r.speed)

    async def _make(self, mode: str, r: Common, audio: bytes | str, prompt_text: str) -> bytes:
        t0, s = time.perf_counter(), self.settings
        if max(len(r.tts_text), len(prompt_text)) > s.text_max_chars:
            raise HTTPException(400, f"text exceeds {s.text_max_chars} characters")
        url = audio if isinstance(audio, str) else None

        def unusable(reason) -> HTTPException:
            if url is not None:
                self.references.forget(url)
            return HTTPException(400, f"Failed to load {'uploaded ' if url is None else ''}prompt audio: {reason}")

        with self._admitted():
            try:
                if url is not None:
                    audio = await self.references.get(url)
                if not audio:
                    raise ValueError("prompt audio is empty")
                if len(audio) > s.prompt_audio_max_bytes:
                    raise ValueError("prompt audio exceeds the configured byte limit")
            except ValueError as exc:
                raise unusable(exc) from exc
            t1 = time.perf_counter()
            async with self._slot():
                t2 = time.perf_counter()
                job = self._preparing.submit(self._prepare, mode, r, audio, prompt_text)
                try:
                    async with asyncio.timeout(s.http_timeout_seconds):
                        request = await asyncio.wrap_future(job)  # which withdraws the job if this is interrupted
                        pcm, t = await asyncio.wrap_future(request.future), request.times
                except PromptError as exc:
                    raise unusable(exc) from exc
                except RequestError as exc:
                    raise HTTPException(400, str(exc)) from exc
                except Unavailable as exc:
                    raise HTTPException(503, str(exc)) from exc
                except TimeoutError as exc:
                    raise HTTPException(503, "CosyVoice inference timed out") from exc.with_traceback(None)  # see below
                except Exception as exc:
                    log.exception("unexpected error in the engine")
                    raise HTTPException(503, f"CosyVoice inference failed: {exc}") from exc
                finally:  # nobody waits any longer; no effect on a request that is done
                    job.add_done_callback(lambda f: f.cancelled() or f.exception() or f.result().future.cancel())
                    # An exception in one of them refers to this frame: a cycle, and the recording would stay in memory.
                    job = request = None
        t3 = time.perf_counter()
        data = await self._run(encode.encode, pcm, r.response_format)
        t4, seconds = time.perf_counter(), len(pcm) / SAMPLE_RATE
        self.totals["audio_seconds"] += seconds
        log.info(
            "id=%.130r mode=%s chars=%d audio=%.2fs total=%.0fms "
            "(load %.0f, queue %.0f, prepare %.0f, speech tokens %.0f, render %.0f, encode %.0f)",
            r.request_id,
            mode,
            len(r.tts_text),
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
            raise HTTPException(503, "CosyVoice inference queue is full")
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
            raise HTTPException(503, "CosyVoice inference queue wait timed out") from exc.with_traceback(None)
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

    def health(self) -> dict:
        s = self.settings
        if trouble := self.engine.trouble(s.stall_seconds):
            raise HTTPException(503, trouble)
        return {
            "status": "healthy",
            "engine": "cv3",
            "version": __version__,
            "capacity": {
                "active": self.active,
                "pending": self.pending,
                "max_concurrency": s.http_max_concurrency,
                "max_pending": s.http_max_pending,
                "queue_wait_seconds": s.http_queue_wait_seconds,
            },
        }

    def metrics(self) -> str:
        """Counters since the start, in the Prometheus text format."""
        gauges = {"active": self.active, "pending": self.pending, "gpu_reserved_bytes": torch.cuda.memory_reserved()}
        engine = {f"engine_{k}": v for k, v in dict(self.engine.counters).items()}  # other threads add to it
        return "".join(f"cosyvoice_{k} {v:.10g}\n" for k, v in sorted({**gauges, **engine, **self.totals}.items()))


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

    app = FastAPI(title="CosyVoice 3 HTTP service", version=__version__, lifespan=lifespan)
    plain = MiB + 24 * settings.text_max_chars  # two texts, in which JSON may need 12 bytes for a character
    app.add_middleware(
        BodyLimits,
        plain=plain,
        multipart=plain + settings.prompt_audio_max_bytes,
        # More than can be served, because some only wait for the result of an earlier attempt.
        requests=2 * (settings.http_max_concurrency + settings.http_max_pending),
    )
    app.add_middleware(Authentication)
    app.add_middleware(Statistics, totals=service.totals)  # comes first
    audio_response = {200: {"content": {t: {} for t in encode.MEDIA_TYPES.values()}}}
    route = functools.partial(app.post, response_class=Response, responses=audio_response)

    def content(f: UploadFile):
        return f.read(settings.prompt_audio_max_bytes + 1)

    @app.exception_handler(RequestValidationError)
    async def invalid(http: Request, exc: RequestValidationError):
        """FastAPI's own answer repeats the input, which can be large, binary, or a URL with a signature."""
        problems = [{k: e[k] for k in ("type", "loc", "msg")} for e in exc.errors()]
        log.info("%s: 422 %s", http.url.path, problems)
        return JSONResponse({"detail": problems}, 422)

    @app.exception_handler(AnyHTTPException)
    async def failed(http: Request, exc: AnyHTTPException):
        """FastAPI blames the client for every error while a body is read, also if the disk for uploads is full."""
        if exc.status_code == 400 and isinstance(exc.__cause__, OSError):
            log.error("%s: 503 cannot read the body: %s", http.url.path, exc.__cause__)
            exc = HTTPException(503, "cannot read the request body")
        return await http_exception_handler(http, exc)

    @app.get("/health")
    async def health():
        return service.health()

    @app.get("/metrics", response_class=PlainTextResponse)
    async def metrics():
        return service.metrics()

    @route("/tts_zeroshot")
    async def tts_zeroshot(http: Request, r: ZeroShotRequest):
        return await service.speak(http, "zero_shot", r, r.prompt_audio_url, r.prompt_text)

    @route("/tts_zeroshot_file")
    async def tts_zeroshot_file(http: Request, r: CommonForm, prompt_audio: Recording, prompt_text: FormText):
        return await service.speak(http, "zero_shot", r, await content(prompt_audio), prompt_text)

    @route("/tts_instruct2")
    async def tts_instruct2(http: Request, r: Instruct2Request):
        return await service.speak(http, "instruct", r, r.prompt_audio_url, r.instruct_text)

    @route("/tts_instruct2_file")
    async def tts_instruct2_file(http: Request, r: CommonForm, prompt_audio: Recording, instruct_text: FormText):
        return await service.speak(http, "instruct", r, await content(prompt_audio), instruct_text)

    @route("/tts_crosslingual")
    async def tts_crosslingual(http: Request, r: CrossLingualRequest):
        return await service.speak(http, "cross_lingual", r, r.prompt_audio_url)

    @route("/tts_crosslingual_file")
    async def tts_crosslingual_file(http: Request, r: CommonForm, prompt_audio: Recording):
        return await service.speak(http, "cross_lingual", r, await content(prompt_audio))

    @route("/tts_sft")
    async def tts_sft():
        raise HTTPException(400, "CosyVoice 3 has no built-in speakers")

    return app


def http_server(app: FastAPI, **options) -> uvicorn.Server:
    """Idle connections have to outlive those that a proxy in front keeps (cloudflared: 90 s): it would otherwise pick
    one that is just being closed.  h11 is slower than httptools, but limits the size of headers.  Without WebSockets,
    whether or not there is a package for them, every request is an ordinary one, for which access.py is made."""
    limits = dict(timeout_keep_alive=120, timeout_graceful_shutdown=30)
    return uvicorn.Server(uvicorn.Config(app, http="h11", ws="none", access_log=False, **limits | options))


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)  # its lines contain the URLs of recordings with signatures
    try:
        settings = Settings.from_env()
    except RuntimeError as exc:
        log.critical("%s", exc)
        sys.exit(2)  # run.sh would try the same settings again in vain
    if not api_key():
        log.warning(
            "all requests are refused: there is no key in VOICE_SERVICE_API_KEY, nor in a readable file with the name "
            "in VOICE_SERVICE_API_KEY_FILE"
        )
    # Reserves the port, so that it does not turn out to be taken when everything is loaded.  Connections are refused
    # until the server listens.  Without the third argument, asyncio does not take it for TCP and delays small packets.
    family = socket.AF_INET6 if ":" in settings.http_host else socket.AF_INET
    port = socket.socket(family, socket.SOCK_STREAM, socket.IPPROTO_TCP)
    port.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    port.bind((settings.http_host, settings.http_port))
    sys.setswitchinterval(5e-4)  # the GPU thread must not wait long for the interpreter
    torch.cuda.set_per_process_memory_fraction(
        min(1.0, settings.gpu_memory_limit_gb * 2**30 / torch.cuda.mem_get_info()[1])
    )
    engine = Engine(
        settings.model_dir, settings.assets_dir, slots=settings.parallel_segments, attempts=settings.attempts
    )
    server = http_server(create_app(engine, settings), log_level="info")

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
