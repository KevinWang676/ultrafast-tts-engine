"""Downloads of recordings, the memory for them, and the results on disk (no GPU needed)."""

import asyncio
import collections
import http.server
import os
import threading
import time

import httpx
import pytest

from cv3 import files, storage

SOUND = bytes(range(256)) * 400  # about 100 kB


class Store(http.server.ThreadingHTTPServer):
    """An object store with all the faults that a network can have.  The path of a URL chooses one."""

    daemon_threads = True

    def __init__(self):
        super().__init__(("127.0.0.1", 0), Handler)
        self.hits, self.left, self.go = collections.Counter(), threading.Event(), threading.Event()
        self.address = f"http://127.0.0.1:{self.server_port}"
        threading.Thread(target=self.serve_forever, daemon=True).start()

    def handle_error(self, *_):
        self.left.set()  # the client has closed the connection


class Handler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def answer(self, status, body=b"", length=None, **headers):
        self.send_response(status)
        self.send_header("Content-Length", str(len(body) if length is None else length))
        for k, v in headers.items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def drip(self, data):
        self.close_connection = True
        for byte in data:
            self.wfile.write(bytes([byte]))
            time.sleep(0.02)

    def do_GET(self):
        path = self.path.partition("?")[0]
        self.server.hits[path] += 1
        n = self.server.hits[path]
        if path.startswith("/ok"):
            self.answer(200, SOUND)
        elif path == "/second":  # the first answer is an error that passes
            self.answer(*((503,) if n == 1 else (200, SOUND)))
        elif path == "/torn":  # ends too early, the first time
            self.close_connection = n == 1
            self.answer(200, SOUND[: 1000 if n == 1 else None], length=len(SOUND))
        elif path == "/busy":
            self.answer(503)
        elif path == "/moved":
            self.answer(302, Location="/ok")
        elif path == "/file":
            self.answer(302, Location="file:///etc/passwd")
        elif path == "/circle":
            self.answer(302, Location="/circle")
        elif path == "/endless":  # does not say how long it is
            self.send_response(200)
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True
            while True:
                self.wfile.write(SOUND)
        elif path == "/drip-head":
            self.drip(b"HTTP/1.1 200 OK\r\nX-Slow: " + bytes(5000))
        elif path == "/drip-body":
            self.send_response(200)
            self.send_header("Content-Length", "5000")
            self.end_headers()
            self.drip(bytes(5000))
        elif path == "/wait":
            self.server.go.wait(10)
            self.answer(200, SOUND)
        else:
            self.answer(404, b"<Error>NoSuchKey</Error>")

    def log_message(self, *_):
        pass


@pytest.fixture
def store(monkeypatch):
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    monkeypatch.setattr(storage, "PAUSES", (0.01, 0.01, 0.01))
    server = Store()
    yield server
    server.shutdown()
    server.server_close()


def load(url, max_bytes=1 << 20):
    async def run():
        async with httpx.AsyncClient(timeout=storage.TIMEOUTS, follow_redirects=True) as client:
            return await storage.download(client, url, max_bytes)

    return asyncio.run(run())


# ---- downloads -----------------------------------------------------------------------------------
def test_passing_failures_are_tried_again(store):
    for path, requests in ("/ok", 1), ("/second", 2), ("/torn", 2), ("/moved", 1):
        assert load(store.address + path) == SOUND and store.hits[path] == requests, path
    assert load(f"  {store.address}/ok\n") == SOUND


@pytest.mark.parametrize("path, requests", [("/missing", 1), ("/busy", 4), ("/file", 1), ("/circle", 21)])
def test_final_failures(store, path, requests):
    with pytest.raises(ValueError) as error:
        load(f"{store.address}{path}?X-Amz-Signature=secret")
    assert store.hits[path] == requests and "secret" not in str(error.value)


def test_nobody_is_there(store):
    store.shutdown()
    store.server_close()
    with pytest.raises(ValueError, match=r"127\.0\.0\.1 cannot be reached") as error:
        load(f"{store.address}/ok?X-Amz-Signature=secret")
    assert "secret" not in str(error.value)


@pytest.mark.parametrize("path", ["/ok", "/endless"])
def test_the_size_is_limited(store, path):
    with pytest.raises(ValueError, match="larger than 50000 bytes"):
        load(store.address + path, max_bytes=50000)
    assert store.hits[path] == 1


@pytest.mark.parametrize("path", ["/drip-head", "/drip-body"])
def test_the_time_is_limited(store, monkeypatch, path):
    """A server that sends something all the time, but next to nothing, never exceeds the limits for a pause."""
    monkeypatch.setattr(storage, "DOWNLOAD_SECONDS", 0.5)
    started = time.monotonic()
    with pytest.raises(ValueError, match=r"did not deliver the recording within 0\.5 s"):
        load(store.address + path)
    assert time.monotonic() - started < 1 and store.left.wait(2)


@pytest.mark.parametrize(
    "url",
    ["", "voice.wav", "/etc/passwd", "file:///etc/passwd", "ftp://host/a", "http://", "http:///a", "http://[/a"]
    + [
        "http://127.0.0.1:99999/",
        "http://127.0.0.1:x/",
        "http://a\x00b/",
        "http://" + "a" * 300 + "/",
        "http://\ud83d/",
    ],
)
def test_odd_urls(store, url):
    with pytest.raises(ValueError):
        load(url)


def test_what_a_url_names():
    v4 = "X-Amz-Algorithm=AWS4-HMAC-SHA256&X-Amz-Credential=a%2Fb&X-Amz-Date=1&X-Amz-Expires=9&X-Amz-SignedHeaders=host"
    for url, name in (
        ("https://b.s3.amazonaws.com/a.wav", None),
        (f"https://b.s3.amazonaws.com/a.wav?{v4}&X-Amz-Security-Token=c&X-Amz-Signature=d", "a.wav"),
        ("https://b.s3.amazonaws.com/a.wav?AWSAccessKeyId=a&Signature=b%3D&Expires=1", "a.wav"),
        (f"https://b.s3.amazonaws.com/a.wav?versionId=7&{v4}&X-Amz-Signature=d", "a.wav?versionId=7"),
        ("https://d.cloudfront.net/a.wav?Expires=1&Signature=b&Key-Pair-Id=c", "a.wav"),
        ("https://b.oss.aliyuncs.com/a.wav?OSSAccessKeyId=a&Expires=1&Signature=b", "a.wav"),
        ("https://b.oss.aliyuncs.com/a.wav?x-oss-process=a&x-oss-signature=b", "a.wav?x-oss-process=a"),
        ("https://host/get?id=1&expires=2", None),  # not signed: who knows what it means
        ("https://host/get?id=2&expires=2", None),
        ("https://host/get?&a&b=#c", "get?a&b="),
    ):
        want = url if name is None else url[: url.index("/", 8) + 1] + name
        assert storage.unsigned(url) == want


# ---- recordings in memory ------------------------------------------------------------------------
class Loader:
    """Stands in for `download`."""

    def __init__(self):
        self.calls, self.cancelled, self.go = [], 0, asyncio.Event()

    async def __call__(self, url):
        self.calls.append(url)
        try:
            await self.go.wait()
        except asyncio.CancelledError:
            self.cancelled += 1
            raise
        if "bad" in url:
            raise ValueError("no such recording")
        return url.partition("?")[0].encode()


def occupied(references):
    """The size of what is in memory; has to agree with the books."""
    size = sum(len(data) for _, data in references._known.values())
    assert references._size == size
    return size


def with_loader(test):
    async def run():
        await test(Loader())
        assert not [t for t in asyncio.all_tasks() if t is not asyncio.current_task()]

    asyncio.run(run())


def test_requests_share_a_download():
    async def test(loader):
        references = storage.References(loader)
        waiting = [asyncio.create_task(references.get("http://h/a?AWSAccessKeyId=1")) for _ in range(5)]
        other = asyncio.create_task(references.get("http://h/a?AWSAccessKeyId=2"))  # its signature may be the valid one
        await asyncio.sleep(0.01)
        waiting[0].cancel()  # the first one, too, may go without harm for the others
        await asyncio.sleep(0.01)
        loader.go.set()
        assert await asyncio.gather(*waiting[1:], other) == [b"http://h/a"] * 5
        assert await references.get("http://h/a?AWSAccessKeyId=3") == b"http://h/a"
        assert len(loader.calls) == 2 and not loader.cancelled and not references._flights
        assert occupied(references) == 10  # although six requests brought it

    with_loader(test)


def test_a_download_ends_when_nobody_waits_any_more():
    async def test(loader):
        references = storage.References(loader)
        waiting = [asyncio.create_task(references.get("http://h/a")) for _ in range(2)]
        await asyncio.sleep(0.01)
        for task in waiting:
            assert not loader.cancelled
            task.cancel()
            await asyncio.sleep(0.01)
        assert loader.cancelled == 1 and not references._flights
        loader.go.set()
        assert await references.get("http://h/a") == b"http://h/a" and len(loader.calls) == 2

    with_loader(test)


def test_failures_are_not_remembered():
    async def test(loader):
        references = storage.References(loader)
        waiting = [asyncio.create_task(references.get("http://h/bad")) for _ in range(3)]
        await asyncio.sleep(0.01)
        loader.go.set()
        assert [str(e) for e in await asyncio.gather(*waiting, return_exceptions=True)] == ["no such recording"] * 3
        with pytest.raises(ValueError):
            await references.get("http://h/bad")
        assert len(loader.calls) == 2

    with_loader(test)


def test_recordings_are_forgotten():
    async def test(loader):
        loader.go.set()
        references = storage.References(loader, seconds=0.2, max_bytes=25)  # room for two of them
        urls = [f"http://h/{i}" for i in range(3)]
        for i in (0, 1, 0, 2, 0, 1):  # 0 is used all the time, so 1 makes room for 2
            assert await references.get(urls[i]) == urls[i].encode()
        assert loader.calls == [urls[0], urls[1], urls[2], urls[1]]
        assert occupied(references) == 20 and list(references._known) == [urls[0], urls[1]]
        references.forget(urls[0] + "?X-Amz-Signature=1")
        references.forget("http://h/unknown")
        assert occupied(references) == 10
        await references.get(urls[0])
        await asyncio.sleep(0.25)
        await references.get(urls[0])
        assert loader.calls[4:] == [urls[0]] * 2 and occupied(references) == 20

    with_loader(test)


# ---- results -------------------------------------------------------------------------------------
def test_fingerprints():
    base = ("a" * 32, "zero_shot", "text", "prompt", b"voice", 1.0, "wav")
    names = {storage.fingerprint(*base)}
    for i, other in enumerate(("b" * 32, "instruct", "text ", "", b"Voice", 1.5, "mp3")):
        names.add(storage.fingerprint(*base[:i], other, *base[i + 1 :]))
    names.add(storage.fingerprint(*base[:2], "tex", "tprompt", *base[4:]))  # the borders count
    names.add(storage.fingerprint(*base[:2], "half an emoji \ud83d", *base[3:]))
    assert len(names) == 10 and None not in names
    assert storage.fingerprint(*base) in names
    for request_id in (None, "", "short", "a" * 129, "a" * 31 + "/", "a" * 31 + "é", "a" * 32 + "\n"):
        assert storage.fingerprint(request_id, "text") is None


def results(path, **limits):
    return storage.Results(str(path), **{"seconds": 100, "max_files": 10, "max_bytes": 1 << 20, **limits})


def age(path, seconds):
    os.utime(path, (time.time() - seconds,) * 2)


def test_results_survive_a_restart_and_expire(tmp_path):
    first = results(tmp_path / "new" / "directory")
    assert first.get("a") is None
    first.put("a", SOUND)
    assert (first.directory.stat().st_mode & 0o777) == 0o700
    second = results(first.directory)
    assert first.get("a") == second.get("a") == SOUND
    age(first.directory / "a.result", 101)
    assert first.get("a") is None
    second.put("b", SOUND)
    assert [p.name for p in first.directory.iterdir()] == ["b.result"]


def test_results_are_limited(tmp_path):
    store = results(tmp_path, max_files=3)
    for i in range(5):
        store.put(f"{i}", SOUND)
        age(tmp_path / f"{i}.result", 50 - i)
    store.put("5", SOUND)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["3.result", "4.result", "5.result"]
    results(tmp_path, max_bytes=2 * len(SOUND) + 100)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["4.result", "5.result"]


def test_damaged_results_are_not_delivered(tmp_path):
    """After a power failure, for example."""
    store = results(tmp_path)
    store.put("a", SOUND)
    good = (tmp_path / "a.result").read_bytes()
    assert files.read(tmp_path / "a.result") == SOUND and files.read(tmp_path / "b.result") is None
    for bad in (b"", good[:20], good[:32], good[:-1], bytes(len(good)), good[:-1] + b"?"):
        (tmp_path / "a.result").write_bytes(bad)
        assert store.get("a") is None
    files.write(tmp_path / "a.result", b"")
    assert store.get("a") == b""


def test_leftovers_are_deleted(tmp_path):
    (tmp_path / "a.result.1.2.tmp").write_bytes(SOUND)  # of a process that was killed
    (tmp_path / "somebody else's").write_bytes(SOUND)
    age(tmp_path / "a.result.1.2.tmp", 101)
    results(tmp_path)
    assert [p.name for p in tmp_path.iterdir()] == ["somebody else's"]


def test_a_full_disk_costs_only_the_second_attempt(tmp_path, monkeypatch, caplog):
    store = results(tmp_path)
    store.put("old", SOUND)
    age(tmp_path / "old.result", 101)  # its deletion makes room

    def full(*_):
        raise OSError(28, "No space left on device")

    with monkeypatch.context() as m:
        m.setattr(os, "replace", full)
        store.put("a", SOUND)
    assert "No space left" in caplog.text and not list(tmp_path.iterdir()) and store.get("a") is None
    store.put("a", SOUND)
    assert store.get("a") == SOUND


def test_threads_can_store_at_the_same_time(tmp_path):
    store = results(tmp_path, max_files=2)
    problems = []

    def work(k):
        for i in range(50):
            store.put(f"{(k + i) % 5}", SOUND)
            if store.get(f"{(k + i) % 5}") not in (None, SOUND):
                problems.append((k, i))

    threads = [threading.Thread(target=work, args=(k,)) for k in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    store.put("last", SOUND)
    assert not problems and store.get("last") == SOUND and len(list(tmp_path.iterdir())) == 2
