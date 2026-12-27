"""The HTTP interface, over a real socket, with a stand-in for the engine (no GPU needed)."""

import collections
import concurrent.futures as cf
import contextlib
import dataclasses
import http.server
import io
import os
import re
import signal
import socket
import subprocess
import tempfile
import threading
import time
import types
import wave
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("fastapi")
import requests

from cv3 import access, encode, storage
from cv3.engine import RequestError, Unavailable
from cv3.prompt import PromptError, decode_audio
from cv3.server import Settings, create_app, http_server, main

from .garbage import cycles, python_makes_some

KEY = "test-key"
AUTH = {"Authorization": f"Bearer {KEY}"}
VOICE = encode.wav((np.sin(np.arange(48000) / 20) * 9000).astype(np.int16))
SPOKEN = (np.sin(np.arange(24000 * 2) / 15) * 12000).astype(np.int16)


class StubEngine:
    """Answers with SPOKEN after `prepare` seconds in the caller's thread and `delay` seconds after that; special texts
    produce the engine's errors."""

    def __init__(self):
        self.prepare, self.delay, self.calls, self.cancelled = 0.0, 0.0, [], 0
        self.counters, self.problem = collections.Counter(), None

    def trouble(self, patience):
        return self.problem

    def submit(self, text, audio, *, mode, prompt_text, speed):
        self.calls.append(dict(text=text, audio=audio, mode=mode, prompt_text=prompt_text, speed=speed))
        for word, error, message in (
            ("BADTEXT", RequestError, "the text contains nothing that can be spoken"),
            ("BADVOICE", PromptError, "reference audio is corrupt"),
            ("DOWN", Unavailable, "the engine is not running"),
            ("BUG", IndexError, "list index out of range"),
        ):
            if word in text:
                raise error(message)
        if not audio.startswith(b"RIFF"):
            raise PromptError("cannot decode reference audio")
        time.sleep(self.prepare)
        request = collections.namedtuple("Request", "future times")(cf.Future(), dict(submit=time.perf_counter()))

        def finish():
            request.times.update(admit=time.perf_counter(), spoken=time.perf_counter())
            if "LATE" in text:
                request.future.set_exception(Unavailable("out of GPU memory"))
            elif not request.future.cancelled():
                request.future.set_result(SPOKEN[:200] if "TINY" in text else SPOKEN)

        request.future.add_done_callback(lambda f: setattr(self, "cancelled", self.cancelled + f.cancelled()))
        threading.Timer(self.delay, finish).start()
        return request


@contextlib.contextmanager
def serving(engine, settings, **options):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    options = dict(host="127.0.0.1", port=port, log_level="warning") | options
    server = http_server(create_app(engine, settings), **options)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    while not server.started:
        time.sleep(0.01)
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        server.should_exit = True
        thread.join(10)


@pytest.fixture
def settings(tmp_path, monkeypatch):
    monkeypatch.setenv("VOICE_SERVICE_API_KEY", KEY)
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    return Settings(
        result_cache_dir=str(tmp_path / "results"),
        http_max_concurrency=2,
        http_max_pending=1,
        http_queue_wait_seconds=1.0,
        http_timeout_seconds=3,
    )


@pytest.fixture
def engine():
    return StubEngine()


@pytest.fixture
def url(engine, settings):
    with serving(engine, settings) as u:
        yield u


@pytest.fixture
def store():
    """An object store: /voice.wav, /garbage and /big exist, and /slow, which takes a second."""

    class Handler(http.server.BaseHTTPRequestHandler):
        hits = collections.Counter()

        def do_GET(self):
            path = self.path.partition("?")[0]
            Handler.hits[path] += 1
            time.sleep(path == "/slow")
            files = {"/voice.wav": VOICE, "/slow": VOICE, "/garbage": b"<html>no audio</html>", "/big": bytes(2 << 20)}
            body = files.get(path)
            self.send_response(200 if body else 404)
            self.send_header("Content-Length", str(len(body or b"")))
            self.end_headers()
            with contextlib.suppress(OSError):  # the client may have gone
                self.wfile.write(body or b"")

        def log_message(self, *args):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}", Handler.hits
    server.shutdown()
    server.server_close()


def upload(url, path="/tts_zeroshot_file", audio=VOICE, headers=AUTH, timeout=20, **data):
    data = {"tts_text": "你好", **({"instruct_text": "开心"} if "instruct" in path else {"prompt_text": "嗯"}), **data}
    files = {"prompt_audio": ("prompt.wav", audio, "audio/wav")}
    return requests.post(url + path, files=files, data=data, headers=headers, timeout=timeout)


def capacity(url):
    return requests.get(url + "/health", timeout=5).json()["capacity"]


def test_health_is_public_and_reports_capacity(url, engine):
    r = requests.get(url + "/health", timeout=5)
    assert r.status_code == 200 and r.json()["status"] == "healthy"
    assert r.json()["capacity"] == {
        "active": 0,
        "pending": 0,
        "max_concurrency": 2,
        "max_pending": 1,
        "queue_wait_seconds": 1.0,
    }
    engine.problem = "the engine stopped"
    assert requests.get(url + "/health", timeout=5).status_code == 503


@pytest.mark.parametrize("path", ["/tts_zeroshot_file", "/tts_instruct2_file", "/metrics", "/docs", "/openapi.json"])
def test_everything_else_needs_the_key(url, engine, path):
    for given in (None, KEY, "Bearer", "Bearer wrong", f"Basic {KEY}"):
        headers = {"Authorization": given} if given else {}
        r = requests.request(
            "GET" if path in ("/metrics", "/docs", "/openapi.json") else "POST", url + path, headers=headers, timeout=5
        )
        assert r.status_code == 401 and r.headers["www-authenticate"] == "Bearer"
    assert not engine.calls


def test_without_a_configured_key_nothing_is_served(url, engine, monkeypatch, tmp_path):
    monkeypatch.setenv("VOICE_SERVICE_API_KEY", "")
    for file in ("", str(tmp_path / "missing"), str(tmp_path)):
        monkeypatch.setenv("VOICE_SERVICE_API_KEY_FILE", file)
        for headers in (AUTH, {}, {"Authorization": "Bearer "}):
            assert upload(url, headers=headers).status_code == 503
    assert not engine.calls and requests.get(url + "/health", timeout=5).status_code == 200


def test_the_key_can_come_from_a_file_and_change(url, monkeypatch, tmp_path):
    def status(key):
        headers = {"Authorization": b"bearer  " + key}
        return requests.get(url + "/metrics", headers=headers, timeout=5).status_code

    monkeypatch.delenv("VOICE_SERVICE_API_KEY")
    monkeypatch.setenv("VOICE_SERVICE_API_KEY_FILE", str(tmp_path / "key"))
    for key in b"first", "zweiter Schlüssel, 第二".encode(), b"\xff\xfe":
        (tmp_path / "key").write_bytes(key + b"\n")
        assert [status(k) for k in (key, key + b"x", key[:-1], "schlüssel".encode())] == [200, 401, 401, 401]
    monkeypatch.setenv("VOICE_SERVICE_API_KEY", "environment")
    assert status(b"environment") == 200 and status(b"\xff\xfe") == 401


def test_nothing_else_is_reachable(url):
    assert requests.get(url + "/health/", timeout=5).status_code == 200  # some monitors ask for it like this
    for path in ("/", "//health", "/health/x", "/metrics/", "/%68ealth/../metrics"):
        assert requests.get(url + path, timeout=5).status_code == 401
    upgrade = {"Connection": "Upgrade", "Upgrade": "websocket", "Sec-WebSocket-Version": "13"}
    r = requests.get(url + "/metrics", headers={**upgrade, "Sec-WebSocket-Key": "dGhlIHNhbXBsZSBub25jZQ=="}, timeout=5)
    assert r.status_code == 401


@pytest.mark.parametrize("fmt, media", [("wav", "audio/wav"), ("mp3", "audio/mpeg"), ("opus", "audio/ogg")])
def test_formats(url, fmt, media):
    r = upload(url, response_format=fmt)
    assert r.status_code == 200 and r.headers["content-type"] == media and len(r.content) >= 1000
    assert r.headers["x-cosyvoice-transport-format"] == fmt and r.headers["x-cosyvoice-cache"] == "BYPASS"
    if fmt == "wav":
        with wave.open(io.BytesIO(r.content)) as w:
            assert (w.getnchannels(), w.getsampwidth(), w.getframerate()) == (1, 2, 24000)
            assert (np.frombuffer(w.readframes(w.getnframes()), "<i2") == SPOKEN).all()


@pytest.mark.parametrize("fmt", ["wav", "mp3", "opus"])
def test_a_clip_may_be_very_short(url, fmt):
    r = upload(url, tts_text="TINY", response_format=fmt)
    assert r.status_code == 200 and len(r.content) > 400


def test_parameters_reach_the_engine(url, engine, store):
    base, _ = store
    link = base + "/voice.wav?X-Amz-Signature=1"

    def post(path, **json):
        return requests.post(url + path, json=json, headers=AUTH, timeout=20)

    answers = [
        upload(url, prompt_text="文本", speed="1.5"),
        upload(url, "/tts_instruct2_file", instruct_text="用四川话", speed="0.5"),
        upload(url, "/tts_crosslingual_file", speed="0.7"),
        post("/tts_zeroshot", tts_text="你好", prompt_text="文本", prompt_audio_url=link),
        post("/tts_instruct2", tts_text="你好", instruct_text="快一点", prompt_audio_url=link, speed=2),
        post("/tts_crosslingual", tts_text="你好", prompt_audio_url=link, speed=1.2),
    ]
    assert [r.status_code for r in answers] == [200] * 6
    assert [(c["mode"], c["prompt_text"], c["speed"]) for c in engine.calls] == [
        ("zero_shot", "文本", 1.5),
        ("instruct", "用四川话", 0.5),
        ("cross_lingual", "", 0.7),
        ("zero_shot", "文本", 1.0),
        ("instruct", "快一点", 2.0),
        ("cross_lingual", "", 1.2),
    ]
    assert all((c["text"], c["audio"]) == ("你好", VOICE) for c in engine.calls)


def test_incomplete_requests(url, engine, store, caplog):
    """The answer names what is wrong, also if the body is something else altogether.  It does not repeat the input."""
    caplog.set_level("INFO")
    recording = {"prompt_audio": ("prompt.wav", VOICE, "audio/wav")}
    by_url = {"prompt_audio_url": store[0] + "/voice.wav"}
    for path, missing in (("zeroshot", "prompt_text"), ("instruct2", "instruct_text"), ("crosslingual", "tts_text")):
        fields = {"tts_text": "你好", "prompt_text": "嗯", "instruct_text": "开心"}
        del fields[missing]
        for r in (
            requests.post(f"{url}/tts_{path}", json=fields | by_url, headers=AUTH, timeout=5),
            requests.post(f"{url}/tts_{path}_file", data=fields, files=recording, headers=AUTH, timeout=5),
        ):
            assert r.status_code == 422 and [e["loc"][-1] for e in r.json()["detail"]] == [missing]
        secret = b'"prompt_audio_url": "http://h/?X-Amz-Signature=secret"'
        for body in (
            dict(data=fields, files=recording),
            dict(data=b"\xff\xfe" * 999),
            dict(data=b"{" + secret),
            dict(data=b"{" + secret + b', "tts_text": "\\ud83d", "speed": NaN}'),
            dict(json={"tts_text": "", "speed": "fast", "response_format": "flac"} | by_url),
        ):
            r = requests.post(f"{url}/tts_{path}", **body, headers=AUTH, timeout=5)
            assert r.status_code == 422 and r.json()["detail"] and len(r.content) < 999
    assert not engine.calls and "secret" not in caplog.text and "422" in caplog.text
    for body in ({}, dict(json={"tts_text": "你好"}), dict(data={"tts_text": "你好"})):
        r = requests.post(url + "/tts_sft", **body, headers=AUTH, timeout=5)
        assert r.status_code == 400 and "no built-in speakers" in r.json()["detail"]


def test_reference_urls_are_downloaded_once(url, store):
    base, hits = store
    before = hits["/voice.wav"]
    for signature in range(3):
        r = requests.post(
            url + "/tts_zeroshot",
            json=dict(
                tts_text="你好", prompt_text="嗯", prompt_audio_url=f"{base}/voice.wav?X-Amz-Signature={signature}"
            ),
            headers=AUTH,
            timeout=20,
        )
        assert r.status_code == 200
    assert hits["/voice.wav"] - before == 1


def test_a_download_does_not_hold_up_other_requests(url, monkeypatch):
    async def busy(*_):  # like one from a server that wants to do harm
        time.sleep(1)
        return VOICE

    monkeypatch.setattr(storage, "download", busy)
    body = dict(tts_text="a", prompt_text="嗯", prompt_audio_url="http://host/a.wav")
    with cf.ThreadPoolExecutor(1) as pool:
        loading = pool.submit(requests.post, url + "/tts_zeroshot", json=body, headers=AUTH, timeout=20)
        time.sleep(0.2)
        assert requests.get(url + "/health", timeout=0.5).ok and not loading.done()
        assert loading.result().status_code == 200


def test_an_error_page_is_not_taken_for_the_recording_forever(url, store):
    base, hits = store
    for _ in range(2):
        body = dict(tts_text="a", prompt_text="嗯", prompt_audio_url=base + "/garbage")
        r = requests.post(url + "/tts_zeroshot", json=body, headers=AUTH, timeout=20)
        assert r.status_code == 400 and "cannot decode" in r.json()["detail"]
    assert hits["/garbage"] == 2


@pytest.mark.parametrize("request_id", [None, "f" * 32])
def test_clients_that_leave_during_the_download(url, engine, store, request_id):
    base, _ = store
    with pytest.raises(requests.exceptions.ReadTimeout):
        requests.post(
            url + "/tts_zeroshot",
            json=dict(tts_text="a", prompt_text="嗯", prompt_audio_url=base + "/slow", request_id=request_id),
            headers=AUTH,
            timeout=0.3,
        )
    time.sleep(0.2)
    assert capacity(url)["pending"] == (1 if request_id else 0)
    time.sleep(1)
    assert capacity(url)["pending"] == 0 and len(engine.calls) == (1 if request_id else 0)


def test_client_errors_are_final(url, store, engine):
    def detail(r, status):
        assert r.status_code == status, r.text
        return r.json()["detail"]

    def by_url(link):
        body = dict(tts_text="a", prompt_text="嗯", prompt_audio_url=link)
        return requests.post(url + "/tts_zeroshot", json=body, headers=AUTH, timeout=20)

    assert detail(upload(url, audio=b""), 400).startswith("Failed to load uploaded prompt audio")
    assert detail(upload(url, tts_text="BADVOICE"), 400).startswith("Failed to load uploaded prompt audio")
    for link in (store[0] + "/garbage", "file:///etc/passwd", store[0] + "/\ud83d", "http://\ud83d/", "http://a\n"):
        assert detail(by_url(link), 400).startswith("Failed to load prompt audio")
    assert "nothing that can be spoken" in detail(upload(url, tts_text="BADTEXT"), 400)
    assert "exceeds" in detail(upload(url, tts_text="长" * 6000), 400)
    assert detail(upload(url, response_format="flac"), 422) and detail(upload(url, speed="fast"), 422)
    assert upload(url).status_code == 200


def test_oversized_uploads_are_refused(engine, settings):
    with serving(engine, dataclasses.replace(settings, prompt_audio_max_bytes=1 << 20)) as url:
        r = upload(url, audio=VOICE + bytes((1 << 20) + 1 - len(VOICE)))
        assert r.status_code == 400 and "byte limit" in r.json()["detail"]
        try:
            assert upload(url, audio=bytes(5 << 20)).status_code == 413
        except requests.ConnectionError:  # the server may answer before the client is done sending
            pass
        assert not engine.calls and upload(url).status_code == 200


def beginning(url, path="/tts_zeroshot_file", size=5 << 20, sent=2 << 20, kind="multipart/form-data; boundary=B"):
    """A connection over which only a part of an upload has come."""
    port = int(url.rpartition(":")[2])
    connection = socket.create_connection(("127.0.0.1", port), timeout=10)
    head = f"POST {path} HTTP/1.1\r\nHost: a\r\nAuthorization: Bearer {KEY}\r\nContent-Type: {kind}\r\n"
    part = 'Content-Disposition: form-data; name="prompt_audio"; filename="a"'
    connection.sendall(f"{head}Content-Length: {size}\r\n\r\n--B\r\n{part}\r\n\r\n".encode() + bytes(sent))
    return connection


def test_uploads_that_stop_arriving_are_given_up(url, monkeypatch):
    monkeypatch.setattr(access.BodyLimits, "SECONDS", 0.5)
    with beginning(url) as connection:
        time.sleep(0.3)
        connection.sendall(bytes(1000))  # is progress
        time.sleep(0.3)
        started = time.time()
        answer = connection.recv(9999)
        assert 0.1 < time.time() - started < 2
    assert answer.startswith(b"HTTP/1.1 503 ") and b"does not arrive" in answer


def test_the_number_of_uploads_is_limited(url, settings):
    """Those that do not get in are told so before they have sent everything."""
    limit = 2 * (settings.http_max_concurrency + settings.http_max_pending)
    open_ = [beginning(url) for _ in range(limit)]
    time.sleep(0.3)
    r = upload(url)
    assert r.status_code == 503 and "too many requests" in r.text and capacity(url)["active"] == 0
    with beginning(url) as connection:
        assert connection.recv(9999).startswith(b"HTTP/1.1 503 ")
    for connection in open_:
        connection.close()
    time.sleep(0.3)
    assert upload(url).status_code == 200


def test_only_uploads_may_be_large(url, engine):
    with beginning(url, "/tts_zeroshot", kind="application/json") as connection:
        assert connection.recv(9999).startswith(b"HTTP/1.1 413 ")
    body = dict(
        tts_text="\U0001f600" * 5000, instruct_text="\0" * 5000, prompt_audio_url="ftp://", request_id=" " * 9999
    )
    r = requests.post(url + "/tts_instruct2", json=body, headers=AUTH, timeout=5)
    assert r.status_code == 400 and "http://" in r.json()["detail"] and not engine.calls


def test_endless_headers_are_refused(url):
    """Without the key, of course."""
    with socket.create_connection(("127.0.0.1", int(url.rpartition(":")[2])), timeout=10) as connection:
        connection.sendall(b"GET /health HTTP/1.1\r\nHost: a\r\nLong: ")
        with pytest.raises(OSError):
            for _ in range(1000):
                connection.sendall(b"a" * 65536)
    assert requests.get(url + "/health", timeout=5).status_code == 200


def test_a_full_disk_is_not_the_fault_of_the_client(url, engine, monkeypatch, caplog):
    def full(*_):
        raise OSError(28, "No space left on device")

    with monkeypatch.context() as m:
        m.setattr(tempfile.SpooledTemporaryFile, "rollover", full)
        r = upload(url, audio=VOICE + bytes(2 << 20))
    assert r.status_code == 503 and "No space left" in caplog.text and not engine.calls
    assert upload(url, audio=VOICE + bytes(2 << 20)).status_code == 200


def test_transient_failures_are_503(url, engine):
    assert upload(url, tts_text="DOWN").status_code == 503
    assert upload(url, tts_text="BUG").status_code == 503  # not 500, after which clients do not try again
    assert upload(url, tts_text="LATE").status_code == 503
    engine.delay = 10
    started = time.time()
    assert upload(url).status_code == 503 and 2.5 < time.time() - started < 5  # http_timeout_seconds
    assert engine.cancelled == 1


def test_full_queue_is_refused_at_once(url, engine, store):
    base, hits = store
    engine.delay = 1.5
    with cf.ThreadPoolExecutor(3) as pool:
        busy = [pool.submit(upload, url) for _ in range(3)]  # two run, one waits up to a second
        time.sleep(0.4)
        assert (capacity(url)["active"], capacity(url)["pending"]) == (2, 1)
        started = time.time()
        r = upload(url)
        by_url = dict(tts_text="a", prompt_text="嗯", prompt_audio_url=base + "/voice.wav")
        s = requests.post(url + "/tts_zeroshot", json=by_url, headers=AUTH, timeout=5)
        assert time.time() - started < 0.3 and not hits  # nothing is downloaded in vain
        for answer in (r, s):
            assert answer.status_code == 503 and answer.json()["detail"] == "CosyVoice inference queue is full"
        codes = sorted(
            (b.result().status_code, b.result().text[:60] if b.result().status_code != 200 else "") for b in busy
        )
    assert codes == [(200, ""), (200, ""), (503, '{"detail":"CosyVoice inference queue wait timed out"}')]
    engine.delay = 0
    assert upload(url).status_code == 200


def test_a_retry_gets_the_first_result(url, engine):
    first, second = (upload(url, request_id="a" * 32, response_format="opus") for _ in range(2))
    assert (
        (first.headers["x-cosyvoice-cache"], second.headers["x-cosyvoice-cache"]) == ("MISS", "HIT")
        and first.content == second.content
        and len(engine.calls) == 1
    )
    other = upload(url, request_id="a" * 32, response_format="wav")  # another format is another result
    assert other.headers["x-cosyvoice-cache"] == "MISS" and len(engine.calls) == 2
    short = [upload(url, request_id="short") for _ in range(2)]  # not specific enough to identify a request
    assert [r.headers["x-cosyvoice-cache"] for r in short] == ["BYPASS"] * 2 and len(engine.calls) == 4


def test_an_id_belongs_to_one_request(url, engine, store):
    """Used for another one by mistake, it must not yield the speech of the first.  A URL that has been signed again is
    no change."""
    base, _ = store
    request = dict(tts_text="一", prompt_text="二", speed=1.0, request_id="g" * 32)
    link = base + "/voice.wav?AWSAccessKeyId=1&Signature="
    for change, state in (
        ({}, "MISS"),
        ({}, "HIT"),
        ({"prompt_audio_url": link + "2"}, "HIT"),
        ({"tts_text": "三"}, "MISS"),
        ({"prompt_text": "三"}, "MISS"),
        ({"speed": 1.5}, "MISS"),
        ({"prompt_audio_url": base + "/slow"}, "MISS"),
        ({}, "HIT"),
    ):
        body = {**request, "prompt_audio_url": link + "1", **change}
        r = requests.post(url + "/tts_zeroshot", json=body, headers=AUTH, timeout=20)
        assert r.headers["x-cosyvoice-cache"] == state, change
    assert upload(url, **request).headers["x-cosyvoice-cache"] == "MISS"
    assert upload(url, **request).headers["x-cosyvoice-cache"] == "HIT"
    assert upload(url, audio=VOICE + b"0", **request).headers["x-cosyvoice-cache"] == "MISS"


def test_simultaneous_attempts_share_one_synthesis(url, engine):
    engine.delay = 0.5
    with cf.ThreadPoolExecutor(5) as pool:
        r = list(pool.map(lambda _: upload(url, request_id="b" * 32), range(5)))
    assert (
        len(engine.calls) == 1
        and len({x.content for x in r}) == 1
        and sorted(x.headers["x-cosyvoice-cache"] for x in r) == ["HIT"] * 4 + ["MISS"]
    )


def test_a_result_is_not_missed_while_it_is_stored(url, engine, monkeypatch):
    """The second attempt comes when the first is almost done, and the look into the cache takes long."""
    look = storage.Results.get

    def slowly(self, key):
        seen = look(self, key)
        time.sleep(0.4)
        return seen

    monkeypatch.setattr(storage.Results, "get", slowly)
    with cf.ThreadPoolExecutor(2) as pool:
        first = pool.submit(upload, url, request_id="e" * 32)
        time.sleep(0.2)
        second = pool.submit(upload, url, request_id="e" * 32)
        assert [r.result().headers["x-cosyvoice-cache"] for r in (first, second)] == ["MISS", "HIT"]
    assert len(engine.calls) == 1


def test_failed_attempts_are_not_remembered(url, engine):
    assert [upload(url, request_id="c" * 32, tts_text=t).status_code for t in ("LATE", "DOWN", "你好")] == [
        503,
        503,
        200,
    ]


def test_the_time_limit_includes_the_preparation(url, engine):
    engine.prepare, engine.delay = 3.5, 2.0  # the limit is 3 seconds
    r = upload(url)
    assert r.status_code == 503 and "timed out" in r.text and r.elapsed.total_seconds() < 3.4
    assert capacity(url)["active"] == 0
    time.sleep(1)
    assert engine.cancelled == 1  # as soon as the preparation is over


@pytest.mark.parametrize("request_id", [None, "d" * 32])
def test_disconnected_clients(url, engine, request_id):
    """With an id the work goes on, because the client will ask again; without one it is cancelled."""
    engine.delay = 1.0
    with pytest.raises(requests.exceptions.ReadTimeout):
        upload(url, timeout=0.3, **({"request_id": request_id} if request_id else {}))
    time.sleep(1.2)
    assert engine.cancelled == (0 if request_id else 1)
    assert capacity(url)["active"] == 0
    if request_id:
        engine.delay = 0
        assert upload(url, request_id=request_id).headers["x-cosyvoice-cache"] == "HIT" and len(engine.calls) == 1


def test_abandoned_recordings_do_not_delay_everything(url, engine):
    """Those that are hard to decode keep their threads busy, but others are not needed for the result of an earlier
    attempt."""
    assert upload(url, request_id="j" * 32).status_code == 200
    engine.prepare = 3.0
    for _ in range(12):
        with pytest.raises(requests.exceptions.ReadTimeout):
            upload(url, timeout=0.1)
    again = upload(url, request_id="j" * 32)
    assert again.headers["x-cosyvoice-cache"] == "HIT" and again.elapsed.total_seconds() < 0.5


def test_nothing_is_prepared_for_clients_that_left(engine, settings, monkeypatch):
    """It would keep the threads busy that others need."""
    submit, go = engine.submit, threading.Event()
    monkeypatch.setattr(engine, "submit", lambda *a, **k: (go.wait(20), submit(*a, **k))[1])

    def leave(_):
        with pytest.raises(requests.exceptions.ReadTimeout):
            upload(url, timeout=0.1)

    # With room for some more: the next client may come before the service has noticed that the last one left.
    with serving(engine, dataclasses.replace(settings, http_max_pending=9)) as url:
        with cf.ThreadPoolExecutor(2) as pool:
            list(pool.map(leave, range(24)))
        while capacity(url)["active"]:
            time.sleep(0.01)
        go.set()
        assert upload(url).status_code == 200
        assert len(engine.calls) == settings.http_max_concurrency + 1  # one per thread, and the last one


def test_requests_at_the_end_of_the_service_can_be_repeated(engine, settings):
    engine.delay = 2.5
    with cf.ThreadPoolExecutor(2) as pool:
        with serving(engine, settings, timeout_graceful_shutdown=1) as url:
            answers = [pool.submit(upload, url, **data) for data in ({}, {"request_id": "k" * 32})]
            time.sleep(0.5)
        assert [a.result().status_code for a in answers] == [503, 503]
        assert all("shutting down" in a.result().text for a in answers)


@pytest.mark.parametrize("original", [8000, 16000, 44100, 48000, 767999])
def test_recordings_can_be_reduced_to_a_sample_rate(engine, settings, original):
    """A tone below 8 kHz stays, one above is gone."""
    t = np.arange(original) / original
    low, high = (np.sin(2 * np.pi * f * t) * 8000 for f in (1000, 11000))
    voice = encode.wav((low + (high if original > 22000 else 0)).astype(np.int16), original)
    with serving(engine, dataclasses.replace(settings, prompt_sample_rate=16000)) as url:
        assert upload(url, audio=voice).status_code == 200
        assert upload(url, audio=b"garbage").status_code == 400
    x, rate = decode_audio(engine.calls[0]["audio"])
    power = np.abs(np.fft.rfft(x * np.hanning(len(x)))) ** 2
    assert rate == 16000 and abs(len(x) - 16000) <= 1 and power.argmax() == 1000
    assert power[995:1006].sum() > 0.999 * power.sum()


@pytest.mark.parametrize("with_id", [False, True])
def test_recordings_are_released_at_once(engine, settings, store, monkeypatch, with_id):
    """After an error, too: its traceback refers to the frames of the service, and these to the recording."""
    if python_makes_some():
        pytest.skip("with this version of Python they stay until the garbage collector runs")

    def of_the_service(o):  # or of the engine
        files = "server.py", "storage.py", "test_server.py"
        here = isinstance(o, types.FrameType) and o.f_code.co_filename.endswith(files)
        return here and o.f_code is not upload.__code__

    def ask(i, text="你好", audio=VOICE):
        return upload(url, audio=audio, tts_text=text, **({"request_id": f"{i:032}"} if with_id else {})).text

    def ask_by_url(i, link):
        body = dict(
            tts_text="你好", prompt_text="嗯", prompt_audio_url=link, request_id=f"{i:032}" if with_id else None
        )
        return requests.post(url + "/tts_zeroshot", json=body, headers=AUTH, timeout=20).status_code

    monkeypatch.setattr(storage, "PAUSES", (0.01,))
    limits = dataclasses.replace(
        settings, http_timeout_seconds=0.8, http_queue_wait_seconds=0.3, prompt_audio_max_bytes=1 << 20
    )
    with serving(engine, limits) as url, cycles(of_the_service) as found:
        for i, text in enumerate(("你好", "BADTEXT", "BADVOICE", "DOWN", "BUG", "LATE")):
            ask(i, text)
        ask(10, audio=b"")
        links = [store[0] + path for path in ("/voice.wav", "/garbage", "/missing", "/big")] + ["http://127.0.0.1:9/"]
        assert [ask_by_url(30 + i, link) for i, link in enumerate(links)] == [200, 400, 400, 400, 400]
        engine.delay = 1.0  # two take too long, and a third one waits for them in vain
        with cf.ThreadPoolExecutor(3) as pool:
            answers = " ".join(pool.map(ask, (20, 21, 22)))
        with pytest.raises(requests.exceptions.ReadTimeout):
            upload(url, timeout=0.2)
        time.sleep(1.2)  # until the service has noticed, and the engine is done
    assert answers.count("inference timed out") == 2 and answers.count("queue wait timed out") == 1
    assert not [o.f_code.co_qualname for o in found]


def test_metrics(url, monkeypatch):
    upload(url)
    upload(url, tts_text="BADTEXT")
    upload(url, headers={})
    upload(url, speed="fast")
    with monkeypatch.context() as m:
        m.setattr(storage, "fingerprint", lambda *_: 1 // 0)  # a mistake in the service
        assert upload(url, request_id="h" * 32).status_code == 500
    text = requests.get(url + "/metrics", headers=AUTH, timeout=5).text
    assert all(f'cosyvoice_requests{{status="{status}"}} 1\n' in text for status in (200, 400, 401, 422, 500))
    assert all(re.fullmatch(r'cosyvoice_\w+(\{status="\d+"\})? \S+', line) for line in text.splitlines())


def test_the_log_tells_why_requests_fail(url, caplog):
    caplog.set_level("INFO")
    upload(url, tts_text="BADTEXT", request_id="i" * 32)
    upload(url, tts_text="LATE")
    lines = {r.levelname: r.getMessage() for r in caplog.records if r.name == "cv3.http"}
    assert lines == {
        "INFO": f"id='{'i' * 32}' mode=zero_shot chars=7: 400 the text contains nothing that can be spoken",
        "WARNING": "id=None mode=zero_shot chars=4: 503 out of GPU memory",
    }


def test_wrong_settings_end_the_service_with_status_2(monkeypatch, caplog):
    monkeypatch.setenv("COSYVOICE_HTTP_PORT", "http")
    with pytest.raises(SystemExit) as end:
        main()
    assert end.value.code == 2 and "COSYVOICE_HTTP_PORT: 'http' is not a number" in caplog.text


def test_the_service_is_started_again_unless_its_settings_are_wrong(tmp_path):
    """deploy/run.sh, with a stand-in for the service: it fails first, then it is killed, and at last it is misled"""
    (service := tmp_path / "python").write_text(
        f"""#!/bin/bash
        echo "$@" $NUMPY_MADVISE_HUGEPAGE >> {tmp_path}/starts
        case $(grep -c . {tmp_path}/starts) in 1) exit 1;; 2) kill -9 $$;; 3) exit 2;; esac"""
    )
    (pause := tmp_path / "sleep").write_text("#!/bin/bash\n")
    service.chmod(0o755), pause.chmod(0o755)
    script = Path(__file__).parents[1] / "deploy" / "run.sh"
    given = os.environ | {"COSYVOICE_PYTHON": str(service), "PATH": f"{tmp_path}:{os.environ['PATH']}"}
    given["NUMPY_MADVISE_HUGEPAGE"] = ""  # as if it was not set
    done = subprocess.run([script], env=given, capture_output=True, text=True, timeout=20)
    assert done.returncode == 2 and (tmp_path / "starts").read_text() == "-m cv3.server 0\n" * 3
    assert re.findall(r"status (\d+)", done.stdout) == ["1", str(128 + signal.SIGKILL)]


def test_settings_come_from_the_environment(monkeypatch):
    for k, v in dict(
        HTTP_MAX_CONCURRENCY="3", HTTP_QUEUE_WAIT_SECONDS="7.5", MODEL_DIR="/m", PROMPT_AUDIO_MAX_BYTES="1"
    ).items():
        monkeypatch.setenv(f"COSYVOICE_{k}", v)
    s = Settings.from_env()
    assert (s.http_max_concurrency, s.http_queue_wait_seconds, s.model_dir, s.prompt_audio_max_bytes) == (
        3,
        7.5,
        "/m",
        1 << 20,
    )
    for k, v in (
        ("HTTP_MAX_CONCURRENCY", "0"),
        ("PARALLEL_SEGMENTS", "-1"),
        ("ATTEMPTS", "0"),
        ("HTTP_PORT", "http"),
        ("HTTP_MAX_PENDING", "2.5"),
        ("HTTP_MAX_PENDING", "-1"),
        ("STALL_SECONDS", "nan"),
    ):
        with monkeypatch.context() as m, pytest.raises(RuntimeError, match=f"COSYVOICE_{k}"):
            m.setenv(f"COSYVOICE_{k}", v)
            Settings.from_env()
    monkeypatch.setenv("COSYVOICE_HTTP_MAX_PENDING", "0")
    monkeypatch.setenv("COSYVOICE_PROMPT_SAMPLE_RATE", " ")  # as if it was not set
    assert Settings.from_env().http_max_pending == 0 == Settings.from_env().prompt_sample_rate
