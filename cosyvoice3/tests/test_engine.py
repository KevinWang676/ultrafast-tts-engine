"""The scheduler: results must not depend on what else is running, and nothing may leak or hang."""

import collections
import concurrent.futures as cf
import math
import os
import queue
import threading
import time
import types
from pathlib import Path

import numpy as np
import pytest
import torch

from cv3 import cuda, encode

from .conftest import ASSETS, MODEL
from .garbage import cycles
from .metrics import mel_distance

FILES = [p for p in os.environ.get("CV3_PROMPTS", "").split(":") if p]
PROMPT_TEXT = "You are a helpful assistant.<|endofprompt|>希望你以后能够做的比我还好呦。"
TEXTS = [
    "今天天气真不错，我们一起去公园散步吧。",
    "The quick brown fox jumps over the lazy dog near the river bank.",
    "你好。",
    "好的，没问题！我马上就到。",
    "收到好友从远方寄来的生日礼物，那份意外的惊喜与深深的祝福，让我心中充满了甜蜜的快乐，笑容如花儿般绽放。",
    "人工智能正在深刻地改变我们的生活方式。从清晨醒来时智能音箱播报的天气，到通勤路上导航软件规划的最佳路线，再到工作中帮助我们整理资料的智能助手，技术已经悄悄融入了每一个角落。然而，真正打动人心的，从来不是冰冷的算法，而是它背后所承载的温度。",
]


@pytest.fixture(scope="module")
def engine():
    if not (MODEL and FILES and torch.cuda.is_available()):
        pytest.skip("needs CV3_MODEL, CV3_PROMPTS and a GPU")
    from cv3.engine import Engine

    e = Engine(MODEL, ASSETS)
    yield e
    e.close()


def jobs():
    audio = [Path(p).read_bytes() for p in FILES]
    for i, text in enumerate(TEXTS * 4):
        mode = ("zero_shot", "instruct", "cross_lingual")[i % 3]
        yield dict(
            text=text,
            audio=audio[i % len(audio)],
            mode=mode,
            prompt_text=PROMPT_TEXT if mode == "zero_shot" else "请用开心的语气说这句话。",
            speed=(1.0, 1.0, 0.8, 1.3)[i % 4],
            seed=i,
        )


def idle(engine) -> bool:
    return not engine._outstanding() and len(engine._free) == engine.lm.slots


def wait_until_idle(engine):
    end = time.time() + 5
    while not idle(engine):
        assert time.time() < end, "segments were left behind"
        time.sleep(0.01)


def test_requests_do_not_influence_each_other(engine):
    todo = list(jobs())
    alone = [engine.synthesize(**j) for j in todo]
    with cf.ThreadPoolExecutor(len(todo)) as pool:
        together = list(pool.map(lambda j: engine.synthesize(**j), todo))
    assert [len(a) for a in alone] == [len(b) for b in together]  # identical speech tokens
    # Sharing a flow batch changes the last bits of the mel (by 1.7e-3 at most, see test_flow.py) and with them the
    # phase of the audio.  Over 1120 renderings in batches of 2 to 8 this moved the log-mel spectrum by 0.27 dB on
    # average and 0.67 dB at most (an utterance of half a second); upstream's fp16 mode is 0.41 dB away from its fp32
    # mode, unrelated utterances 11 dB from each other.
    distance = sorted(
        mel_distance(*(torch.from_numpy(v / 32768).float() for v in pair)) for pair in zip(alone, together)
    )
    print("log-mel distance, batched against alone:", " ".join(f"{v:.2f}" for v in distance), "dB")
    assert distance[-1] < 1.0 and np.mean(distance) < 0.4
    wait_until_idle(engine)


def test_cancelled_requests_free_their_slots(engine):
    todo = list(jobs())
    for delay in (0.0, 0.01, 0.05, 0.15):
        requests = [engine.submit(**j) for j in todo]
        time.sleep(delay)
        for r in requests[::2]:
            r.future.cancel()
        for r in requests[1::2]:
            assert len(r.future.result(30)) > 2400
        wait_until_idle(engine)
    survivor = engine.synthesize(**todo[1])
    assert len(survivor) == len(engine.synthesize(**todo[1]))


def test_audio_is_released_at_once(engine):
    from cv3.engine import Request

    good = next(jobs())
    with cycles(lambda o: isinstance(o, (Request, cf.Future))) as found:
        with pytest.raises(ValueError, match="too short"):
            engine.synthesize(**good | dict(audio=encode.wav(np.full(3000, 9000, np.int16))))
        engine.synthesize(**good)
        with pytest.raises(ValueError):
            engine.synthesize(**good | dict(text="。！"))
        engine.submit(**good).future.cancel()
        wait_until_idle(engine)
    assert not found


def test_running_segments_do_not_wait_for_many_prompts(engine, monkeypatch):
    tokens, real = [0], (engine.lm.prefill, engine.lm.decode)  # tokens: of the prompts admitted before each chunk

    def prefill(prompts):
        tokens[-1] += sum(len(embedding) for _, embedding in prompts)
        real[0](prompts)

    def decode(*args):
        tokens.append(0)
        real[1](*args)

    monkeypatch.setattr(engine.lm, "prefill", prefill)
    monkeypatch.setattr(engine.lm, "decode", decode)
    engine.synthesize(**next(jobs()) | dict(text=TEXTS[4] * 20))
    print("prompt tokens admitted before a chunk:", [n for n in tokens if n])
    assert sum(tokens) > 2000 and max(tokens) <= engine.prefill_budget


def test_a_new_voice_does_not_exceed_the_time_limit(engine, monkeypatch):
    from cv3.engine import Unavailable

    good, real, go = next(jobs()), engine.encoder, threading.Event()
    with monkeypatch.context() as m:
        m.setattr(engine, "encoder", lambda *a: (go.wait(20), real(*a))[1])
        start = time.monotonic()
        with pytest.raises(Unavailable, match="longer than 0.3 s"):
            engine.synthesize(**good | dict(audio=good["audio"] + b"\4"), timeout=0.3)
        assert time.monotonic() - start < 5
        go.set()
    assert len(engine.synthesize(**good)) > 24000
    wait_until_idle(engine)


def test_memory_of_unusual_requests_is_given_back(engine, monkeypatch):
    from cv3.engine import SPARE_MEMORY

    good, limit = next(jobs()), engine._usual_memory + SPARE_MEMORY
    one_piece = TEXTS[-1].replace("，", "").replace("。", "")
    assert len(engine.synthesize(**good | dict(text=one_piece, speed=0.25))) > 50 * 24000
    grown = torch.cuda.memory_reserved()
    monkeypatch.setattr("cv3.engine.IDLE_SECONDS", 0.2)
    assert len(engine.synthesize(**good)) > 24000  # with it the shorter time takes effect
    time.sleep(1)
    left = torch.cuda.memory_reserved()
    print(f"GiB reserved: {engine._usual_memory / 2**30:.2f}, then {grown / 2**30:.2f}, idle {left / 2**30:.2f}")
    assert left < limit < grown
    assert len(engine.synthesize(**good)) > 24000


def test_a_hang_is_noticed_even_while_a_voice_is_computed(engine, monkeypatch):
    good, real, go = next(jobs()), engine.encoder, threading.Event()
    voice = good["audio"] + b"\0"  # not in the cache
    monkeypatch.setattr(engine, "encoder", lambda *a: (go.wait(20), real(*a))[1])
    assert engine.trouble(0.2) is None
    with cf.ThreadPoolExecutor(1) as pool:
        answer = pool.submit(engine.synthesize, **good | dict(audio=voice))
        time.sleep(0.5)
        assert "no progress" in engine.trouble(0.2)
        go.set()
        assert len(answer.result(20)) > 24000
    assert engine.trouble(0.2) is None
    wait_until_idle(engine)


@pytest.mark.parametrize("part, others", [("_advance", True), ("_submit_audio", False)])
def test_a_hang_is_noticed_even_if_all_clients_leave(engine, monkeypatch, part, others):
    """With and without others who try it, too, and give up soon."""
    good, reports = next(jobs()), []
    engine.synthesize(**good)
    busy, x, real, end = torch.cuda.Stream(), torch.eye(8192, device="cuda"), getattr(engine, part), None

    def blocked(*args):  # the engine's work has to wait for products that take about two seconds
        nonlocal x, end
        if end is None:
            busy.wait_stream(engine.stream)  # nothing may run next to a graph, see cuda.Graph
            with torch.cuda.stream(busy):
                for _ in range(150):
                    x = x @ x
            end = busy.record_event()
        engine.stream.wait_event(end)
        return real(*args)

    with monkeypatch.context() as m:
        m.setattr(engine, part, blocked)
        request = engine.submit(**good)
        while not (end and (engine._running if part == "_advance" else engine._rendering)):
            time.sleep(0.01)
        request.future.cancel()
        start = time.monotonic()
        while not end.query():
            request = engine.submit(**good) if others else None
            time.sleep(0.1)
            if request:
                request.future.cancel()
            time.sleep(0.01)
            reports.append((time.monotonic() - start, engine.trouble(0.7)))
    late = [r for t, r in reports[:-1] if t > 0.8]
    assert len(late) > 8 and all(late), reports
    wait_until_idle(engine)
    assert engine.trouble(0.2) is None and len(engine.synthesize(**good)) > 24000


@pytest.mark.parametrize("part", ["_submit_audio", "set_rows"])
def test_a_blocked_call_is_noticed_even_if_all_clients_leave(engine, monkeypatch, part):
    """What the GPU thread is busy with at the moment is in none of the queues."""
    owner, there, go = engine if part == "_submit_audio" else engine.lm, threading.Event(), threading.Event()
    real, request = getattr(owner, part), engine.submit(**next(jobs()) | dict(text=TEXTS[4]))  # a single segment
    while not engine._running:
        time.sleep(0.001)
    with monkeypatch.context() as m:
        m.setattr(owner, part, lambda *a: (there.set(), go.wait(20), real(*a))[2])
        if part == "set_rows":  # is needed to take the segments out of the batch
            request.future.cancel()
        assert there.wait(20)
        request.future.cancel()
        time.sleep(0.5)
        report = engine.trouble(0.3)
        go.set()
    wait_until_idle(engine)
    assert "no progress" in report and engine.trouble(0.3) is None


def test_audio_that_is_not_delivered_is_noticed(engine, monkeypatch):
    """The thread that delivers it hangs, while the other one goes on with new requests."""
    good, go, requests, end = next(jobs()), threading.Event(), [], time.monotonic() + 5
    engine.synthesize(**good)
    with monkeypatch.context() as m:
        m.setattr("cv3.engine.is_mute", lambda *_: go.wait(20) and False)
        while not (trouble := engine.trouble(0.5)) and time.monotonic() < end:
            requests.append(engine.submit(**good))
            time.sleep(0.05)
        go.set()
        assert all(len(r.future.result(20)) > 24000 for r in requests)
    assert trouble and "no progress" in trouble and engine.trouble(0.5) is None
    wait_until_idle(engine)


def test_impatient_clients_are_not_a_hang(engine):
    """They give up before anything is complete and try again at once, so there is always something to do."""
    long, waiting = next(jobs()) | dict(text=TEXTS[5]), collections.deque()
    engine.synthesize(**long)
    end = time.monotonic() + 1.5
    while time.monotonic() < end:
        waiting.append(engine.submit(**long))
        time.sleep(0.01)
        if len(waiting) == 4:
            waiting.popleft().future.cancel()
        assert engine.trouble(0.5) is None
    for r in waiting:
        r.future.cancel()
    wait_until_idle(engine)


def test_a_request_after_a_long_pause_is_not_a_hang():
    """Not even if it arrives at the very moment in which somebody asks."""
    from cv3.engine import Engine

    class Idle:
        fatal, progress, _delivering = None, time.monotonic() - 100, math.inf

        def _outstanding(self):
            self.progress = time.monotonic()
            return True

    assert Engine.trouble(Idle(), 30) is None


def test_slow_decoding_is_not_a_hang(engine, monkeypatch):
    from cv3.prompt import decode_audio

    good, go = next(jobs()), threading.Event()
    monkeypatch.setattr("cv3.engine.decode_audio", lambda audio: (go.wait(20), decode_audio(audio))[1])
    with cf.ThreadPoolExecutor(1) as pool:
        answer = pool.submit(engine.synthesize, **good | dict(audio=good["audio"] + b"\1"))
        time.sleep(0.5)
        assert engine.trouble(0.2) is None
        go.set()
        assert len(answer.result(20)) > 24000


@pytest.mark.parametrize("part", ["encoder", "_submit_audio"])
@pytest.mark.parametrize(
    "error",
    [
        torch.cuda.OutOfMemoryError("CUDA out of memory. Tried to allocate 2.00 GiB."),
        cuda.CudaError("make graph: out of memory (2)"),
        RuntimeError("cuFFT error: CUFFT_ALLOC_FAILED"),
        RuntimeError("cuBLAS error: CUBLAS_STATUS_ALLOC_FAILED when calling `cublasCreate(handle)`"),
        RuntimeError("Unable to find a valid cuDNN algorithm to run convolution"),
    ],
)
def test_lack_of_memory_is_the_problem_of_one_request(engine, monkeypatch, part, error):
    from cv3.engine import Unavailable

    def fail(*_):
        partly = torch.empty(1 << 30, dtype=torch.uint8, device="cuda")  # noqa: F841 - the traceback refers to it
        raise error

    good, before = next(jobs()), torch.cuda.memory_reserved()
    engine._voices.clear()
    with monkeypatch.context() as m, pytest.raises(Unavailable, match="out of GPU memory"):
        m.setattr(engine, part, fail)
        engine.synthesize(**good)
    assert torch.cuda.memory_reserved() < before + (1 << 29)  # others need it, too
    assert engine.fatal is None and len(engine.synthesize(**good)) > 24000
    wait_until_idle(engine)


def test_without_page_locked_memory(engine, monkeypatch):
    """There is not much of it under WSL."""
    good, real, refused = next(jobs()) | dict(text=TEXTS[4]), torch.empty, []  # a single segment
    expected = engine.synthesize(**good | dict(audio=good["audio"] + b"with"))

    def empty(*shape, pin_memory=False, **how):
        if pin_memory:
            refused.append(shape)
            raise RuntimeError("CUDA error: out of memory")
        return real(*shape, **how)

    monkeypatch.setattr(torch, "empty", empty)
    again = engine.synthesize(**good | dict(audio=good["audio"] + b"without"))  # the same voice, but it is not known
    assert np.array_equal(again, expected) and len(refused) > 4


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_finished_clips_are_not_freed_during_a_capture():
    """PyTorch would record an event for each on the stream that is being captured, and fail at its next use."""
    from cv3.engine import Engine

    request = types.SimpleNamespace(prompt=types.SimpleNamespace(loudness=0.0), deliver=lambda *_: None)
    segment = types.SimpleNamespace(request=request, index=0)
    stub = types.SimpleNamespace(
        _finishing=queue.SimpleQueue(),
        _spent=collections.deque(),
        _rendering=collections.deque(range(3)),
        _try_again=lambda *_: False,
        counters=collections.Counter(),
    )
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        for _ in range(3):
            clip = torch.zeros((1, 9000), dtype=torch.int16, device="cuda")
            host = torch.empty(clip.shape, dtype=torch.int16, pin_memory=True).copy_(clip, non_blocking=True)
            stub._finishing.put((stream.record_event(), host, [(segment, 9000)]))
    del host
    stub._finishing.put(None)
    finisher = threading.Thread(target=Engine._finish_loop, args=(stub,))
    with cuda.Graph(stream):
        finisher.start()
        finisher.join()
    assert stub.counters["segments"] == 3
    torch.empty((1, 9000), dtype=torch.int16, pin_memory=True)
    stub._spent.clear()
    torch.empty((1, 9000), dtype=torch.int16, pin_memory=True)


def test_a_strange_recording_is_the_problem_of_one_request(engine, monkeypatch):
    good = next(jobs())
    with monkeypatch.context() as m, pytest.raises(ZeroDivisionError):
        m.setattr(engine, "encoder", lambda *_: 1 / 0)
        engine.synthesize(**good | dict(audio=good["audio"] + b"\3"))
    assert engine.fatal is None and len(engine.synthesize(**good)) > 24000


@pytest.mark.parametrize("part", ["encoder", "_advance", "_submit_audio"])
def test_other_errors_of_the_gpu_are_final(weights, monkeypatch, part):
    """Nobody is left waiting, whatever stage the requests are in."""
    from cv3.engine import Engine, Unavailable

    engine, work = Engine(MODEL, ASSETS, chunk=2, warm_up=False), list(jobs())[:6]

    def fail(*_):
        time.sleep(0.2)  # until all requests are there
        raise RuntimeError("CUDA error: unspecified launch failure")

    def ask(i):
        with pytest.raises(Unavailable, match=r"the engine stopped.*launch failure"):
            engine.synthesize(**work[i] | dict(audio=work[i]["audio"] + bytes(i)), timeout=10)  # all voices are new

    monkeypatch.setattr(engine, part, fail)
    with cf.ThreadPoolExecutor(len(work)) as pool:
        list(pool.map(ask, range(len(work))))
    assert "launch failure" in engine.trouble(60) and not engine._open
    with pytest.raises(Unavailable, match="not running"):
        engine.submit(**work[0])
    engine.close()


def test_closing(weights):
    """Everybody gets an answer, and nothing is left running."""
    from cv3.engine import Engine, Unavailable

    engine, work = Engine(MODEL, ASSETS, chunk=2, warm_up=False), next(jobs()) | dict(text=TEXTS[5] * 3)
    engine.synthesize(**work)
    helpers = list(engine.text._normalize._idle.queue)
    requests = [engine.submit(**work) for _ in range(4)]
    while not engine._running:
        time.sleep(0.001)
    engine.close()
    for r in requests:
        with pytest.raises(Unavailable, match="shutting down"):
            r.future.result(0)
    assert engine.stream.query() and not engine.lm.ahead
    assert helpers and all(p.poll() is not None for p in helpers)


def test_everything_runs_on_one_stream(engine):
    """See cuda.Graph."""
    good = next(jobs())
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as profile:
        engine.synthesize(**good | dict(audio=good["audio"] + b"\2"))  # with the analysis of a new voice
        wait_until_idle(engine)
    events = [e for e in profile.profiler.kineto_results.events() if e.device_type() == torch.profiler.DeviceType.CUDA]
    kernels = collections.Counter(
        e.device_resource_id() for e in events if e.duration_ns() and "wait" not in e.name().lower()
    )
    print(kernels)
    assert len(kernels) == 1 and sum(kernels.values()) > 5000


def test_bounds_of_the_length():
    """2 to 20 speech tokens per token of upstream's `tts_text`, to which its `prompt_text` does not belong."""
    from cv3.engine import length_bounds

    head, spoken = [0] * 7, [0] * 3
    assert length_bounds("zero_shot", head, spoken) == length_bounds("instruct", head, spoken) == (6, 60)
    assert length_bounds("cross_lingual", head, spoken) == (20, 200)


def test_mute_clips_are_recognised():
    from cv3.engine import is_mute

    rng, voice = np.random.default_rng(0), types.SimpleNamespace(loudness=-20.0)
    syllables = np.repeat(10 ** rng.uniform(-2, 0, 40), 2400)  # a level that varies every 0.1 s, as much as in speech

    def clip(level, envelope=1.0):
        return (rng.normal(size=96000) * envelope * 10 ** (level / 20) * 32768).clip(-32768, 32767).astype(np.int16)

    assert is_mute(clip(-45), voice)  # soft noise
    assert is_mute(np.zeros(96000, np.int16), voice) and is_mute(np.zeros(100, np.int16), voice)
    assert not is_mute(clip(-20, syllables), voice)
    assert not is_mute(clip(-30, syllables), voice)  # whispered
    assert not is_mute(clip(-25), voice)  # loud noise is something else

    voice.loudness = -57.0  # a very quiet recording: the noise of a mute clip is not much quieter
    assert is_mute(clip(-67), voice)
    assert is_mute(clip(-84, np.repeat([1, 0.2], 48000)), voice)  # the softer half is gone in 16 bits
    assert not is_mute(clip(-55, syllables), voice) and not is_mute(clip(-62, syllables), voice)


def test_failed_segments_are_made_again(engine, monkeypatch):
    good = next(jobs())

    def run(attempts):
        monkeypatch.setattr(engine, "attempts", attempts)
        before = engine.counters.copy()
        clip = engine.synthesize(**good)
        change = engine.counters - before
        assert change["segments"] == 1 and len(clip) > 9600  # something is delivered in any case
        return len(clip), [change[k] for k in ("attempts_mute", "attempts_no_end", "segments_failed")]

    first, counts = run(3)
    assert counts == [0, 0, 0] and run(1) == (first, counts)

    with monkeypatch.context() as m:
        m.setattr("cv3.engine.is_mute", lambda *_: True)
        third, counts = run(3)
        assert counts == [3, 0, 1] and run(1) == (first, [1, 0, 1])
        verdicts = iter((True, False))
        m.setattr("cv3.engine.is_mute", lambda *_: next(verdicts))
        second, counts = run(3)
        assert counts == [1, 0, 0]
        assert len({first, second, third}) == 3  # each attempt has its own random numbers

    monkeypatch.setattr("cv3.engine.MAX_RATIO", 3)  # speech needs more than 3 tokens per text token
    assert run(3)[1] == [0, 3, 1] and run(1)[1] == [0, 1, 1]
    # An attempt that already failed for want of an end is not made again because it is mute, too.
    monkeypatch.setattr("cv3.engine.is_mute", lambda *_: True)
    assert run(3)[1] == [1, 3, 1] and run(1)[1] == [1, 1, 1]
    wait_until_idle(engine)


def test_second_attempts_leave_everything_else_alone(engine, monkeypatch):
    todo = list(jobs())
    before = [len(engine.synthesize(**j)) for j in todo]
    rejected = set(before[::4])  # all of them texts of one segment
    monkeypatch.setattr("cv3.engine.is_mute", lambda pcm, _: len(pcm) in rejected)
    with cf.ThreadPoolExecutor(len(todo)) as pool:
        after = list(pool.map(lambda j: len(engine.synthesize(**j)), todo))
    assert [a != b for a, b in zip(before, after)] == [n in rejected for n in before]

    text, parts = todo[5], []
    monkeypatch.setattr("cv3.engine.is_mute", lambda pcm, _: parts.append(pcm))
    whole = engine.synthesize(**text)
    first = next(p for p in parts if np.array_equal(p, whole[: len(p)]))
    rest = whole[len(first) :]
    assert len(rest) > 24000
    monkeypatch.setattr("cv3.engine.is_mute", lambda pcm, _: len(pcm) == len(first))
    again = engine.synthesize(**text)
    assert len(again) != len(whole)
    pair = (torch.from_numpy(v / 32768).float() for v in (rest, again[-len(rest) :]))
    assert mel_distance(*pair) < 1.0  # see above


def test_client_errors(engine):
    from cv3.engine import RequestError

    good = next(jobs())
    for change in (
        dict(text=""),
        dict(text="。！"),
        dict(speed=9.0),
        dict(speed=float("nan")),
        dict(mode="sft"),
        dict(audio=b""),
        dict(audio=b"RIFF"),
        dict(prompt_text="很长的文本" * 1500),
    ):
        with pytest.raises(ValueError):
            engine.synthesize(**good | change)
    with pytest.raises(RequestError):
        engine.synthesize(**good | dict(text="   "))
    assert len(engine.synthesize(**good)) > 24000
