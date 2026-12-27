"""Recordings that clients name by URL."""

from __future__ import annotations

import asyncio
import collections
import concurrent.futures as cf
import contextlib
import dataclasses
import http.cookiejar
import re
import threading
import time
from collections.abc import Awaitable, Callable
from urllib.parse import urlsplit

import httpx

TIMEOUTS = httpx.Timeout(20, connect=5)  # seconds without any progress
DOWNLOAD_SECONDS = 60.0  # for all attempts together
PAUSES = 0.5, 1.0, 2.0  # seconds between them
PASSING = {408, 425, 429, 500, 502, 503, 504}  # status codes that may be another one the next time
REDIRECTS = 20  # as many as browsers follow
HEADERS = {"Accept": "audio/*, */*;q=0.9", "Accept-Encoding": "identity"}
COMPRESSED = re.compile(r"\b(gzip|compress|deflate|br|zstd)\b", re.IGNORECASE)  # other encodings mean nothing
# Parameters that sign a URL: Amazon S3, Google Cloud Storage and Alibaba OSS in the present style, ...
SIGNATURE = re.compile(
    r"x-(amz|goog|oss)-(algorithm|signature-version|credential|date|expires|signedheaders|additional-headers"
    r"|security-token|signature)",
    re.IGNORECASE,
)
# ... and in the former one, like CloudFront.  Those of the second group belong to a signature only next to a key.
KEY_ID = {"awsaccesskeyid", "googleaccessid", "ossaccesskeyid", "key-pair-id"}
BY_KEY = {"signature", "expires", "policy", "security-token"}


class Unusable(ValueError):
    """There is no recording at the URL.  The message, as every one from here, does not contain the URL: that can have a
    signature or a password"""


class Unreachable(Exception):
    """The recording cannot be loaded now; another attempt may succeed."""


def unsigned(url: str) -> str:
    """What stays the same when a URL is signed again.  Unknown parameters count: at worst, a recording is downloaded
    twice, but none is ever taken for another one."""
    address, _, query = url.partition("#")[0].partition("?")
    parameters = [(p.partition("=")[0].lower(), p) for p in query.split("&") if p]
    ignored = KEY_ID | BY_KEY if any(name in KEY_ID for name, _ in parameters) else set()
    kept = [p for name, p in parameters if name not in ignored and not SIGNATURE.fullmatch(name)]
    return f"{address}?{'&'.join(kept)}" if kept else address


async def download(client: httpx.AsyncClient, url: str, max_bytes: int) -> bytes:
    """What may be a passing failure is tried again, before it is reported as Unreachable."""
    url = url.strip()
    if not re.match(r"https?://[^/]", url, re.IGNORECASE):
        raise Unusable("the URL has to begin with http:// or https://")
    if not url.isprintable():  # control characters, or half of an emoji
        raise Unusable("the URL contains characters that do not belong into one")
    try:
        host = urlsplit(url).hostname
    except ValueError:  # its message can contain a password
        host = None
    if not host:
        raise Unusable("the URL is malformed")
    try:
        async with asyncio.timeout(DOWNLOAD_SECONDS):
            for pause in (*PAUSES, None):
                try:
                    return await _fetch(client, url, host, max_bytes)
                except Unreachable:
                    if pause is None:
                        raise
                await asyncio.sleep(pause)
    except TimeoutError:
        raise Unreachable(f"{host} did not deliver the recording within {DOWNLOAD_SECONDS:g} s") from None


async def _fetch(client: httpx.AsyncClient, url: str, host: str, max_bytes: int) -> bytes:
    """httpx could follow redirects and decompress what comes.  But for the former it first reads the whole answer that
    redirects, and it does the latter without a limit: a server could fill the memory with a few hundred bytes."""
    data, cookies = bytearray(), httpx.Cookies()  # some servers set them with a redirect, and then expect them
    try:
        request, login = client.build_request("GET", url, headers=HEADERS), httpx.USE_CLIENT_DEFAULT  # that of the URL
        for _ in range(REDIRECTS + 1):
            sent = client.send(request, stream=True, auth=login, follow_redirects=False)
            async with contextlib.aclosing(await sent) as answer:
                if answer.next_request:
                    request, login = answer.next_request, httpx.Auth()  # none: a server must not choose one
                    cookies.extract_cookies(answer)
                    cookies.set_cookie_header(request)
                    continue
                if not answer.is_success:
                    error = Unreachable if answer.status_code in PASSING else Unusable
                    raise error(f"{host} answered with status {answer.status_code}")
                if COMPRESSED.search(answer.headers.get("Content-Encoding", "")):
                    raise Unusable(f"{host} sends the recording compressed, although it was asked not to")
                async for part in answer.aiter_raw():
                    data += part
                    if len(data) > max_bytes:
                        raise Unusable(f"the recording is larger than {max_bytes} bytes")
                return bytes(data)
        raise Unusable(f"{host} redirects too often")
    except (httpx.TimeoutException, httpx.NetworkError, httpx.RemoteProtocolError, httpx.ProxyError) as exc:
        data.clear()  # these exceptions can be in reference cycles of their libraries, and refer to this frame
        raise Unreachable(f"{host} cannot be reached or does not answer completely ({type(exc).__name__})") from exc
    except (Unreachable, Unusable):
        raise
    except Exception as exc:  # odd URLs fail in many ways
        raise Unusable(f"cannot load anything from {host} ({type(exc).__name__})") from exc


class Downloads:
    """download() in a thread of its own: with a byte at a time, or with headers that do not end, a server can keep an
    event loop busy, and that must not be the one that serves the requests"""

    def __init__(self, max_bytes: int):
        self._max_bytes = max_bytes
        # Without the two kinds of cookies that there are: all downloads would share them.  _fetch has some for each
        policy = http.cookiejar.DefaultCookiePolicy(netscape=False, rfc2965=False)
        self._client = httpx.AsyncClient(timeout=TIMEOUTS, cookies=http.cookiejar.CookieJar(policy))
        started = cf.Future()
        self._thread = threading.Thread(
            target=asyncio.run, args=(self._run(started),), name="indextts-download", daemon=True
        )
        self._thread.start()
        self._loop, self._end = started.result(10)

    async def _run(self, started: cf.Future) -> None:
        async with self._client:
            end = asyncio.Event()
            started.set_result((asyncio.get_running_loop(), end))
            await end.wait()

    async def __call__(self, url: str) -> bytes:
        work = download(self._client, url, self._max_bytes)
        return await asyncio.wrap_future(asyncio.run_coroutine_threadsafe(work, self._loop))

    def close(self) -> None:
        """What is still being downloaded is cancelled."""
        self._loop.call_soon_threadsafe(self._end.set)
        self._thread.join(10)  # asking for the address of a host cannot be cancelled, and may take longer


@dataclasses.dataclass
class _Flight:
    task: asyncio.Task
    waiting: int = 0


class References:
    """Recordings by URL.  Recently used ones stay in memory, and requests that want the same one at the same time share
    one download, which ends when all of them have gone.  Only to be used in the event loop."""

    def __init__(self, load: Callable[[str], Awaitable[bytes]], *, seconds: float = 3600, max_bytes: int = 256 << 20):
        self._load, self.seconds, self.max_bytes = load, seconds, max_bytes
        self._known: collections.OrderedDict[str, tuple[float, bytes]] = collections.OrderedDict()  # valid until, data
        self._size = 0
        self._flights: dict[str, _Flight] = {}  # by the whole URL, because one signature may be valid and another not

    async def get(self, url: str) -> bytes:
        name = unsigned(url)
        until, data = self._known.get(name, (0.0, b""))
        if time.monotonic() < until:
            self._known.move_to_end(name)
            return data
        if url not in self._flights:
            self._flights[url] = _Flight(asyncio.create_task(self._load(url)))
        flight = self._flights[url]
        flight.waiting += 1
        try:
            data = await asyncio.shield(flight.task)
        finally:
            flight.waiting -= 1
            if not flight.waiting:
                del self._flights[url]
                flight.task.cancel()  # without effect if it is done
            del flight  # its exception refers to this frame: a cycle, which would keep what was downloaded in memory
        self.forget(url)
        self._known[name] = time.monotonic() + self.seconds, data
        self._size += len(data)
        while self._size > self.max_bytes:
            self._size -= len(self._known.popitem(last=False)[1][1])
        return data

    def forget(self, url: str) -> None:
        """For recordings that turn out to be unusable: it may have been an error page."""
        self._size -= len(self._known.pop(unsigned(url), (0.0, b""))[1])
