"""The HTTP interface, over a real socket, with a stand-in for the engine (no GPU needed)."""

import collections
import concurrent.futures as cf
import contextlib
import dataclasses
import gc
import http.server
import io
import json
import os
import re
import signal
import socket
import subprocess
import sys
import threading
import time
import types
import wave
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("fastapi")
import av
import requests

from itts import access, audio, download, encode
from itts.engine import RequestError, Unavailable
from itts.server import Settings, create_app, http_server, main, tidy_up

from .garbage import cycles, python_makes_some

KEY = "test-key"
AUTH = {"Authorization": f"Bearer {KEY}"}
VOICE = encode.wav((np.sin(np.arange(48000) / 20) * 9000).astype(np.int16))
SPOKEN = (np.sin(np.arange(24000 * 2) / 15) * 12000).astype(np.int16)
ROUTES = ("/tts_url", "/tts", "/audio/speech")


class StubEngine:
    """Answers with SPOKEN after `prepare` seconds in the caller's thread and `delay` seconds after that; special texts
    produce the engine's errors."""

    def __init__(self):
        self.prepare, self.delay, self.calls, self.cancelled = 0.0, 0.0, [], 0
        self.counters, self.problem = collections.Counter(), None

    def trouble(self, patience):
        return self.problem

    def submit(self, text, recordings, *, seed, heard):
        sounds = [read() for _, read in recordings]
        self.calls.append(dict(text=text, keys=[k for k, _ in recordings], sounds=sounds, seed=seed))
        for word, error, message in (
            ("BADTEXT", RequestError, "the text contains nothing that can be spoken"),
            ("DOWN", Unavailable, "the engine is not running"),
            ("BUG", IndexError, "list index out of range"),
        ):
            if word in text:
                raise error(message)
        time.sleep(self.prepare)
        request = collections.namedtuple("Request", "future times")(cf.Future(), dict(submit=time.perf_counter()))
        pcm = SPOKEN[:200] if "TINY" in text else SPOKEN

        def finish():
            request.times.update(admit=time.perf_counter(), spoken=time.perf_counter())
            if "LATE" in text:
                request.future.set_exception(Unavailable("out of GPU memory"))
            elif "MUTE" in text:
                request.future.set_exception(RequestError("the model said nothing for a sentence"))
            elif not request.future.cancelled():
                for part in np.array_split(pcm, 3) if heard else ():
                    heard(part)
                request.future.set_result(pcm)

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
def media(tmp_path):
    """A directory as upstream's checkout has it: assets/speaker.json and recordings"""
    (tmp_path / "assets").mkdir()
    (tmp_path / "assets" / "a.wav").write_bytes(VOICE)
    (tmp_path / "assets" / "b.wav").write_bytes(encode.wav(SPOKEN))
    (tmp_path / "assets" / "garbage.wav").write_bytes(b"no audio")
    voices = {"both": ["assets/a.wav", "assets/b.wav"], "one": ["assets/a.wav"], "lost": ["assets/none.wav"]}
    (tmp_path / "assets" / "speaker.json").write_text(json.dumps(voices), "utf-8")
    return tmp_path


@pytest.fixture
def settings(media, monkeypatch):
    monkeypatch.setenv("VOICE_SERVICE_API_KEY", KEY)
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    return Settings(
        speakers=str(media / "assets" / "speaker.json"),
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
    """An object store: /voice.wav, /garbage and /big exist, and /slow, which takes a second.  /broken fails."""

    class Handler(http.server.BaseHTTPRequestHandler):
        hits = collections.Counter()

        def do_GET(self):
            path = self.path.partition("?")[0]
            Handler.hits[path] += 1
            time.sleep(path == "/slow")
            files = {"/voice.wav": VOICE, "/slow": VOICE, "/garbage": b"<html>no audio</html>", "/big": bytes(2 << 20)}
            body = files.get(path)
            self.send_response(200 if body else 502 if path == "/broken" else 404)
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


def post(url, path="/tts_url", headers=AUTH, timeout=20, **body):
    return requests.post(url + path, json=body, headers=headers, timeout=timeout)


@pytest.fixture
def ask(url, media):
    """A request to /tts_url with a recording that exists"""

    def go(text="你好", *, base=None, timeout=20, headers=AUTH, **more):
        body = dict(text=text, audio_paths=[str(media / "assets" / "a.wav")]) | more
        return post(base or url, headers=headers, timeout=timeout, **body)

    return go


def capacity(url):
    return requests.get(url + "/health", timeout=5).json()["capacity"]


def refused(r, status, *words):
    """Whether this is upstream's answer to a request that fails"""
    assert r.status_code == status and r.headers["content-type"] == "application/json", r.text
    body = r.json()
    assert set(body) == {"status", "error"} and body["status"] == "error" and isinstance(body["error"], str)
    return all(w in body["error"] for w in words)


def test_health_is_public_and_reports_capacity(url, engine):
    r = requests.get(url + "/health", timeout=5)
    body = r.json()
    assert r.status_code == 200 and body["status"] == "healthy" and body["message"] == "Service is running"
    assert abs(body["timestamp"] - time.time()) < 5
    assert body["capacity"] == {"active": 0, "pending": 0, "max_concurrency": 2, "max_pending": 1}
    engine.problem = "the engine stopped"
    r = requests.get(url + "/health", timeout=5)
    assert r.status_code == 503 and r.json() == {"status": "unhealthy", "error": "the engine stopped"}


@pytest.mark.parametrize("path", [*ROUTES, "/audio/voices", "/metrics", "/docs", "/openapi.json"])
def test_everything_else_needs_the_key(url, engine, path):
    for given in (None, KEY, "Bearer", "Bearer wrong", f"Basic {KEY}"):
        headers = {"Authorization": given} if given else {}
        r = requests.request("POST" if path in ROUTES else "GET", url + path, headers=headers, timeout=5)
        assert r.status_code == 401 and r.headers["www-authenticate"] == "Bearer"
    assert not engine.calls


def test_without_a_configured_key_nothing_is_served(url, ask, engine, monkeypatch, tmp_path):
    monkeypatch.setenv("VOICE_SERVICE_API_KEY", "")
    for file in ("", str(tmp_path / "missing"), str(tmp_path)):
        monkeypatch.setenv("VOICE_SERVICE_API_KEY_FILE", file)
        for headers in (AUTH, {}, {"Authorization": "Bearer "}):
            assert ask(headers=headers).status_code == 503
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


def test_browsers_of_other_sites_may_ask(url, ask):
    """As with upstream.  They still need the key."""
    headers = {"Origin": "https://example.com", "Access-Control-Request-Method": "POST"}
    headers["Access-Control-Request-Headers"] = "authorization,content-type"
    r = requests.options(url + "/tts_url", headers=headers, timeout=5)
    assert r.status_code == 200 and r.headers["access-control-allow-origin"] == "https://example.com"
    r = ask(headers=AUTH | {"Origin": "https://example.com"})
    assert r.status_code == 200 and r.headers["access-control-allow-origin"] in ("*", "https://example.com")


# ---- what comes back -----------------------------------------------------------------------------
def test_wav(ask):
    for given in ({}, {"response_format": "wav"}, {"response_format": "mp3"}, {"response_format": None}):
        r = ask(**given)
        assert r.status_code == 200 and r.headers["content-type"] == "audio/wav"
        assert "x-voice-transport-format" not in r.headers
        with wave.open(io.BytesIO(r.content)) as w:
            assert (w.getnchannels(), w.getsampwidth(), w.getframerate()) == (1, 2, 24000)
            assert (np.frombuffer(w.readframes(w.getnframes()), "<i2") == SPOKEN).all()


@pytest.mark.parametrize("name", ["opus", "OPUS", " Opus "])
def test_opus(ask, name):
    r = ask(response_format=name)
    assert r.status_code == 200 and r.headers["content-type"] == "audio/ogg"
    assert r.headers["x-voice-transport-format"] == "opus" and r.content[:4] == b"OggS"
    with av.open(io.BytesIO(r.content)) as f:
        stream = f.streams.audio[0]
        x = np.concatenate([p.to_ndarray().reshape(-1) for p in f.decode(stream)]).astype(np.float64)
        rate = stream.codec_context.rate
    assert stream.codec_context.name in ("opus", "libopus") and abs(len(x) / rate - len(SPOKEN) / 24000) < 1e-3
    spectrum = np.abs(np.fft.rfft(x * np.hanning(len(x))))
    assert abs(spectrum.argmax() * rate / len(x) - 24000 / 15 / 2 / np.pi) < 2


@pytest.mark.parametrize("fmt", ["wav", "opus"])
def test_a_clip_may_be_very_short(ask, fmt):
    r = ask("TINY", response_format=fmt)
    assert r.status_code == 200 and len(r.content) >= 400


def test_parameters_reach_the_engine(url, ask, engine, store, media):
    a, b = (str(media / "assets" / n) for n in ("a.wav", "b.wav"))
    link = store[0] + "/voice.wav?X-Amz-Signature=1"
    answers = [
        ask("一"),
        ask("二", seed=5),
        ask("三", seed="17", audio_paths=[a, b, a]),
        ask("四", seed=None, audio_paths=[link, b]),
        post(url, "/tts", text="五", character="both"),
        post(url, "/audio/speech", input="六", voice="one", model="tts-1", response_format="opus"),
    ]
    assert [r.status_code for r in answers] == [200] * 6
    assert [r.headers["content-type"] for r in answers] == ["audio/wav"] * 6  # /audio/speech knows no other format
    assert [(c["text"], c["seed"], len(c["keys"])) for c in engine.calls] == [
        ("一", 8, 1), ("二", 5, 1), ("三", 17, 3), ("四", None, 2), ("五", None, 2), ("六", None, 1)
    ]  # fmt: skip
    keys = [c["keys"] for c in engine.calls]
    assert keys[2] == [keys[0][0], keys[4][1], keys[0][0]]  # a recording given twice counts twice
    assert keys[3] == keys[4] and keys[5] == keys[0]  # the content identifies a voice, not where it comes from
    x, rate = engine.calls[2]["sounds"][1]
    assert rate == 24000 and x.dtype == np.float32 and (np.round(x[0] * 32768) == SPOKEN).all()


def test_interjections_are_replaced_as_in_upstream(url, ask, engine):
    """Only on the routes that take the name of a voice"""
    post(url, "/tts", text="嗯，嘿嘿，嗨，哈哈哈", character="one")
    post(url, "/audio/speech", input="嗯", voice="one", model="")
    ask("嗯，嘿")
    assert [c["text"] for c in engine.calls] == ["EN4，HEI1HEI1，HAI4，HA1HA1哈", "EN4", "嗯，嘿"]


def test_voices(url, media):
    def voices():
        r = requests.get(url + "/audio/voices", headers=AUTH, timeout=5)
        assert r.status_code == 200
        return r.json()

    assert voices() == json.loads((media / "assets" / "speaker.json").read_text("utf-8"))
    (media / "assets" / "speaker.json").unlink()
    assert voices() == []


# ---- errors --------------------------------------------------------------------------------------
def test_requests_that_cannot_succeed(url, ask, engine, media, caplog):
    """Upstream answers all of them with status 500 and says what is wrong."""
    a = str(media / "assets" / "a.wav")
    assert refused(post(url, audio_paths=[a]), 500, "'text' is missing")
    assert refused(post(url, text="a"), 500, "'audio_paths' is missing")
    assert refused(post(url, "/tts", text="a"), 500, "'character' is missing")
    assert refused(post(url, "/tts", character="one"), 500, "'text' is missing")
    assert refused(post(url, "/tts", text="a", character="nobody"), 500, "no voice", "nobody")
    assert refused(post(url, "/tts", text="a", character=["one"]), 500, "no voice")
    assert refused(post(url, "/tts", text="a", character="lost"), 500, "recording 1 cannot be loaded")
    assert refused(post(url, "/audio/speech", input="a", voice="one"), 500, "'model' is missing")
    for paths in ([], a, None, 5, {"a": 1}):
        assert refused(ask(audio_paths=paths), 500, "list of paths or URLs")
    assert refused(ask(audio_paths=[a, 5]), 500, "path or a URL")
    assert refused(ask(audio_paths=[a, "/does/not/exist.wav"]), 500, "recording 2 cannot be loaded")
    (media / "assets" / "empty.wav").write_bytes(b"")
    assert refused(ask(audio_paths=[a, str(media / "assets" / "empty.wav")]), 500, "recording 2", "empty")
    assert refused(ask(audio_paths=[a, "/dev/null"]), 500, "recording 2", "not a file")
    assert refused(ask(audio_paths=["\0"]), 500, "recording 1")
    assert refused(ask(audio_paths=[str(media / "assets" / "garbage.wav")]), 500, "recording")
    for text in (None, 5, ["a"]):
        assert refused(ask(text), 500, "text has to be a string")
    for seed in ("x", [1]):
        assert refused(ask(seed=seed), 500, "seed is not an integer")
    assert refused(ask("BADTEXT"), 500, "nothing that can be spoken")
    assert refused(ask("MUTE"), 500, "said nothing")
    assert refused(ask("长" * 5001), 500, "more than 5000 characters")
    assert refused(ask(audio_paths=[a] * 17), 500, "more than 16 recordings")
    infinite = json.dumps(dict(text="a", audio_paths=[a], seed=float("inf"))).encode()
    for body in (b"", b"{", b"\xff\xfe" * 99, b"[1]", b'"a"', b"null", infinite):
        r = requests.post(url + "/tts_url", data=body, headers=AUTH, timeout=5)
        assert refused(r, 500, "JSON" if body != infinite else "seed is not an integer")
    assert ask().status_code == 200


def test_transient_failures_are_503(ask, engine):
    assert refused(ask("DOWN"), 503, "not running")
    assert refused(ask("LATE"), 503, "out of GPU memory")
    assert refused(ask("BUG"), 500, "IndexError")
    engine.delay = 10
    started = time.time()
    assert refused(ask(), 503, "takes too long") and 2.5 < time.time() - started < 5  # http_timeout_seconds
    assert engine.cancelled == 1


def test_a_decoder_that_was_lost_can_be_there_the_next_time(ask, engine, monkeypatch):
    def lost(_):
        raise audio.DecoderLost("the decoder of the recording was killed")

    with monkeypatch.context() as m:
        m.setattr(audio, "decode", lost)
        assert refused(ask(), 503, "was killed")
    assert ask().status_code == 200


# ---- recordings by URL ---------------------------------------------------------------------------
def test_recordings_are_downloaded_once(ask, store):
    base, hits = store
    for signature in range(3):
        link = f"{base}/voice.wav?X-Amz-Signature={signature}"
        assert ask(audio_paths=[link, link]).status_code == 200
    assert hits["/voice.wav"] == 1


def test_a_download_does_not_hold_up_other_requests(url, ask, monkeypatch):
    async def busy(*_):  # like one from a server that wants to do harm
        time.sleep(1)
        return VOICE

    monkeypatch.setattr(download, "download", busy)
    with cf.ThreadPoolExecutor(1) as pool:
        loading = pool.submit(ask, audio_paths=["http://host/a.wav"])
        time.sleep(0.2)
        assert requests.get(url + "/health", timeout=0.5).ok and not loading.done()
        assert loading.result().status_code == 200


def test_an_error_page_is_not_taken_for_the_recording_forever(ask, store):
    base, hits = store
    for _ in range(2):
        assert refused(ask(audio_paths=[base + "/garbage"]), 500, "recording")
    assert hits["/garbage"] == 2


def test_recordings_that_cannot_be_loaded(ask, store, engine, monkeypatch):
    monkeypatch.setattr(download, "PAUSES", (0.01,))
    base, _ = store
    link = base + "/none?X-Amz-Signature=secret"
    r = ask(audio_paths=[base + "/voice.wav", link])
    assert refused(r, 500, "recording 2 cannot be loaded") and "secret" not in r.text
    for path in (base + "/broken?X-Amz-Signature=secret", "http://127.0.0.1:9/a?X-Amz-Signature=secret"):
        r = ask(audio_paths=[path])
        assert refused(r, 503, "recording 1 cannot be loaded") and "secret" not in r.text
    for form in "ftp://{}", "https:/{}", "'https://{}'", "\ufeffhttps://{}":
        r = ask(audio_paths=[form.format("user:secret@host/a.wav?X-Amz-Signature=secret")])
        assert refused(r, 500, "the URL has to begin with http:// or https://") and "secret" not in r.text
    for path in ("http://\ud83d/", "http://a\n", "http://", "ftp://a/b.wav", "file:///etc/passwd"):
        assert ask(audio_paths=[path]).status_code in (500, 503)
    assert not engine.calls


def test_large_recordings_are_refused(engine, settings, store, media, ask):
    (media / "assets" / "big.wav").write_bytes(VOICE + bytes((1 << 20) + 1 - len(VOICE)))
    with serving(engine, dataclasses.replace(settings, reference_max_bytes=1 << 20)) as url:
        for path in (store[0] + "/big", str(media / "assets" / "big.wav")):
            assert refused(ask(base=url, audio_paths=[path]), 500, "larger than 1048576 bytes")
        assert ask(base=url).status_code == 200


# ---- load ----------------------------------------------------------------------------------------
def test_full_queue_is_refused_at_once(url, ask, engine, store):
    base, hits = store
    engine.delay = 1.5
    with cf.ThreadPoolExecutor(3) as pool:
        busy = [pool.submit(ask) for _ in range(3)]  # two run, one waits up to a second
        time.sleep(0.4)
        assert (capacity(url)["active"], capacity(url)["pending"]) == (2, 1)
        started = time.time()
        for r in (ask(), ask(audio_paths=[base + "/voice.wav"])):
            assert refused(r, 503, "queue is full")
        assert time.time() - started < 0.3 and not hits  # nothing is downloaded in vain
        answers = sorted((b.result() for b in busy), key=lambda r: r.status_code)
    assert [r.status_code for r in answers] == [200, 200, 503] and refused(answers[2], 503, "waited too long")
    engine.delay = 0
    assert ask().status_code == 200


def test_the_time_limit_includes_the_preparation(url, ask, engine):
    engine.prepare, engine.delay = 3.5, 2.0  # the limit is 3 seconds
    r = ask()
    assert refused(r, 503, "too long") and r.elapsed.total_seconds() < 3.4
    assert capacity(url)["active"] == 0
    time.sleep(1)
    assert engine.cancelled == 1  # as soon as the preparation is over


def test_disconnected_clients(url, ask, engine, store):
    engine.delay = 1.0
    for more in ({}, {"audio_paths": [store[0] + "/slow"]}):
        with pytest.raises(requests.exceptions.ReadTimeout):
            ask(timeout=0.3, **more)
        time.sleep(0.2)
        assert capacity(url)["active"] == capacity(url)["pending"] == 0
    time.sleep(1)
    assert engine.cancelled == 1 and len(engine.calls) == 1


def test_nothing_is_prepared_for_clients_that_left(engine, settings, monkeypatch, ask):
    """It would keep the threads busy that others need."""
    submit, go = engine.submit, threading.Event()
    monkeypatch.setattr(engine, "submit", lambda *a, **k: (go.wait(20), submit(*a, **k))[1])

    def leave(_):
        with pytest.raises(requests.exceptions.ReadTimeout):
            ask(base=url, timeout=0.1)

    # With room for some more: the next client may come before the service has noticed that the last one left.
    with serving(engine, dataclasses.replace(settings, http_max_pending=9)) as url:
        with cf.ThreadPoolExecutor(2) as pool:
            list(pool.map(leave, range(24)))
        while capacity(url)["active"]:
            time.sleep(0.01)
        go.set()
        assert ask(base=url).status_code == 200
        assert len(engine.calls) == settings.http_max_concurrency + 1  # one per thread, and the last one


def test_requests_at_the_end_of_the_service_can_be_repeated(engine, settings, ask):
    engine.delay = 2.5
    with cf.ThreadPoolExecutor(1) as pool:
        with serving(engine, settings, timeout_graceful_shutdown=1) as url:
            answer = pool.submit(ask, base=url)
            time.sleep(0.5)
        assert refused(answer.result(), 503, "shutting down")


def beginning(url, size, sent=1000):
    """A connection over which only a part of a request has come."""
    connection = socket.create_connection(("127.0.0.1", int(url.rpartition(":")[2])), timeout=10)
    head = f"POST /tts_url HTTP/1.1\r\nHost: a\r\nAuthorization: Bearer {KEY}\r\nContent-Type: application/json\r\n"
    connection.sendall(f"{head}Content-Length: {size}\r\n\r\n".encode() + b" " * sent)
    return connection


def test_bodies_are_limited(url, ask, engine, monkeypatch):
    with beginning(url, 5 << 20, sent=2 << 20) as connection:
        assert connection.recv(9999).startswith(b"HTTP/1.1 413 ")
    monkeypatch.setattr(access.BodyLimits, "SECONDS", 0.5)
    with beginning(url, 9999) as connection:  # and then nothing more comes
        assert connection.recv(9999).startswith(b"HTTP/1.1 503 ")
    assert not engine.calls
    assert refused(ask("\U0001f600" * 5000 + "a"), 500, "more than")
    assert ask("\U0001f600" * 5000).status_code == 200


def test_endless_headers_are_refused(url):
    """Without the key, of course."""
    with socket.create_connection(("127.0.0.1", int(url.rpartition(":")[2])), timeout=10) as connection:
        connection.sendall(b"GET /health HTTP/1.1\r\nHost: a\r\nLong: ")
        with pytest.raises(OSError):
            for _ in range(1000):
                connection.sendall(b"a" * 65536)
    assert requests.get(url + "/health", timeout=5).status_code == 200


# ---- operation -----------------------------------------------------------------------------------
def test_recordings_are_released_at_once(engine, settings, store, monkeypatch, ask):
    """After an error, too: its traceback refers to the frames of the service, and these to the recording."""
    if python_makes_some():
        pytest.skip("with this version of Python they stay until the garbage collector runs")

    def of_the_service(o):
        files = "server.py", "download.py", "test_server.py"
        if not isinstance(o, types.FrameType) or not o.f_code.co_filename.endswith(files):
            return False
        if o.f_code.co_name in ("_fetch", "download"):  # the libraries behind them have cycles of their own
            return bool(o.f_locals.get("data"))
        return o.f_code.co_name not in ("go", "post")

    monkeypatch.setattr(download, "PAUSES", (0.01,))
    limits = dataclasses.replace(
        settings, http_timeout_seconds=0.8, http_queue_wait_seconds=0.3, reference_max_bytes=1 << 20
    )
    with serving(engine, limits) as url, cycles(of_the_service) as found:
        for text in ("你好", "BADTEXT", "MUTE", "DOWN", "BUG", "LATE"):
            ask(text, base=url, response_format="opus")
        links = [store[0] + path for path in ("/voice.wav", "/garbage", "/missing", "/big")] + ["http://127.0.0.1:9/"]
        assert [ask(base=url, audio_paths=[x]).status_code for x in links] == [200, 500, 500, 500, 503]
        engine.delay = 1.0  # two take too long, and a third one waits for them in vain
        with cf.ThreadPoolExecutor(3) as pool:
            answers = " ".join(r.text for r in pool.map(lambda _: ask(base=url), range(3)))
        with pytest.raises(requests.exceptions.ReadTimeout):
            ask(base=url, timeout=0.2)
        time.sleep(1.2)  # until the service has noticed, and the engine is done
    assert answers.count("takes too long") == 2 and answers.count("waited too long") == 1
    assert not [o.f_code.co_qualname for o in found]


def test_metrics(url, ask):
    ask()
    ask("BADTEXT")
    ask("LATE")
    ask(headers={})
    text = requests.get(url + "/metrics", headers=AUTH, timeout=5).text
    assert all(f'indextts_requests{{status="{status}"}} 1\n' in text for status in (200, 401, 500, 503))
    assert "indextts_audio_seconds 2\n" in text
    assert all(re.fullmatch(r'indextts_\w+(\{status="\d+"\})? \S+', line) for line in text.splitlines())


def test_the_log_tells_what_happened(ask, caplog):
    caplog.set_level("INFO")
    ask()
    ask("BADTEXT")
    ask("BUG")
    lines = [(r.levelname, r.getMessage()) for r in caplog.records if r.name == "indextts.http"]
    assert lines[0][0] == "INFO" and lines[0][1].startswith("chars=2 recordings=1 audio=2.00s total=")
    assert lines[1] == ("INFO", "chars=7: 500 the text contains nothing that can be spoken")
    assert [x[0] for x in lines[2:]] == ["ERROR", "WARNING"] and "IndexError" in lines[3][1]


def test_the_garbage_collector_leaves_alone_what_was_loaded():
    loaded, before = [[] for _ in range(1000)], gc.get_freeze_count()
    try:
        tidy_up()
        assert gc.get_freeze_count() >= before + len(loaded)
    finally:
        gc.unfreeze()


def test_settings_come_from_the_environment(monkeypatch):
    given = dict(HTTP_MAX_CONCURRENCY="3", HTTP_QUEUE_WAIT_SECONDS="7.5", MODEL_DIR="/m", REFERENCE_MAX_BYTES="1")
    for k, v in given.items():
        monkeypatch.setenv(f"INDEXTTS_{k}", v)
    s = Settings.from_env(http_port=9)
    assert (s.http_max_concurrency, s.http_queue_wait_seconds, s.model_dir) == (3, 7.5, "/m")
    assert s.reference_max_bytes == 1 << 20 and s.http_port == 9
    assert Settings.from_env(model_dir="/n").model_dir == "/n"  # the command line takes precedence
    for k, v in (
        ("HTTP_MAX_CONCURRENCY", "0"),
        ("HTTP_PORT", "http"),
        ("HTTP_PORT", "65536"),
        ("HTTP_MAX_PENDING", "2.5"),
        ("HTTP_MAX_PENDING", "-1"),
        ("STALL_SECONDS", "nan"),
        ("OPUS_BITRATE", "loud"),
        ("RULES", "2.0"),
    ):
        with monkeypatch.context() as m, pytest.raises(RuntimeError, match=f"INDEXTTS_{k}"):
            m.setenv(f"INDEXTTS_{k}", v)
            Settings.from_env()
    monkeypatch.setenv("INDEXTTS_HTTP_MAX_PENDING", "0")
    monkeypatch.setenv("INDEXTTS_OPUS_BITRATE", " ")  # as if it was not set
    assert Settings.from_env().http_max_pending == 0 and Settings.from_env().opus_bitrate == "32k"


@pytest.mark.parametrize("words, reason", [(["--port", "x"], "invalid int value"), ([], "INDEXTTS_RULES: '2.0'")])
def test_wrong_settings_end_the_service_with_status_2(monkeypatch, capsys, words, reason):
    monkeypatch.setattr(sys, "argv", ["server.py", *words])
    monkeypatch.setenv("INDEXTTS_RULES", "2.0")
    with pytest.raises(SystemExit) as end:
        main()
    assert end.value.code == 2 and reason in capsys.readouterr().err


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
    given = os.environ | {"INDEXTTS_PYTHON": str(service), "PATH": f"{tmp_path}:{os.environ['PATH']}"}
    given["NUMPY_MADVISE_HUGEPAGE"] = ""  # as if it was not set
    done = subprocess.run([script, "--port", "1"], env=given, capture_output=True, text=True, timeout=20)
    assert done.returncode == 2 and (tmp_path / "starts").read_text() == "-m itts.server --port 1 0\n" * 3
    assert re.findall(r"status (\d+)", done.stdout) == ["1", str(128 + signal.SIGKILL)]
