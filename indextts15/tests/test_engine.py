"""The scheduler: tokens and sound against upstream's, no influence of what else is running, and nothing may leak or
hang"""

import collections
import concurrent.futures as cf
import dataclasses
import itertools
import os
import threading
import time

import numpy as np
import pytest
import torch

from . import reference
from .conftest import ASSETS, MODEL, UPSTREAM, divided, level, recording, upstream_results
from .garbage import cycles

TEXTS = [
    "今天天气真不错，我们一起去公园散步吧。",
    "The quick brown fox jumps over the lazy dog near the river bank.",
    "你好。",
    "好的，没问题！我马上就到。",
    "收到好友从远方寄来的生日礼物，那份意外的惊喜与深深的祝福，让我心中充满了甜蜜的快乐，笑容如花儿般绽放。",
    "人工智能正在深刻地改变我们的生活方式。从清晨醒来时智能音箱播报的天气，到通勤路上导航软件规划的最佳路线，再到工作中帮助我们整理资料的智能助手，"
    "技术已经悄悄融入了每一个角落。然而，真正打动人心的，从来不是冰冷的算法，而是它背后所承载的温度。",
]


@pytest.fixture(scope="module")
def voices() -> list[str]:
    paths = [os.path.join(UPSTREAM, "examples", f"voice_{i:02d}.wav") for i in (1, 4, 7, 10)]
    if not (UPSTREAM and os.path.exists(paths[0])):
        pytest.skip("needs INDEXTTS_UPSTREAM")
    return paths


@pytest.fixture(scope="module")
def jobs(voices) -> list[dict]:
    """Requests of all kinds: one to four voices, one to several sentences"""
    out = []
    for i, text in enumerate(TEXTS * 4):
        many = (1, 1, 2, 1, 3, 4)[i % 6]
        out.append(dict(text=text, recordings=[recording(voices[(i + k) % 4]) for k in range(many)], seed=i))
    return out


def idle(engine) -> bool:
    return not engine._outstanding() and len(engine._free) == engine.lm.slots


def wait_until_idle(engine):
    end = time.time() + 5
    while not idle(engine):
        assert time.time() < end, "sentences were left behind"
        time.sleep(0.01)
    assert not engine.state.any() and not engine.drawn.any()  # whoever gets a cache relies on it


def spoken(engine, **job):
    """-> samples, tokens of the sentences"""
    request = engine.submit(**job)
    pcm = request.future.result(60)
    return pcm, [t.tolist() for t in request.tokens]


# ---- against upstream ----------------------------------------------------------------------------
def agreement(engine, results, sentences) -> tuple[int, int, int]:
    """Two implementations draw the same tokens until rounding decides about one of them; from there on they go
    different ways, which are equally good.  -> tokens in common, sentences that part before their end, sentences"""
    common = parted = 0
    each = iter(sentences)
    for job in results:
        pcm, tokens = spoken(engine, text=job["text"], recordings=[recording(p) for p in job["refs"]], seed=job["seed"])
        assert len(tokens) == len(job["tokens"])
        for ours in tokens:
            theirs = next(each).tokens
            same = next((i for i, (a, b) in enumerate(zip(ours, theirs)) if a != b), min(len(ours), len(theirs)))
            common, parted = common + same, parted + (ours != theirs)
        if tokens == [[int(t) for t in s] for s in job["tokens"]]:
            theirs = job["wav"].reshape(-1).float()
            assert len(pcm) == len(theirs)
            ours = torch.from_numpy(pcm).float()
            error, distance = level(ours, theirs), reference.mel_distance(ours, theirs)
            print(f"{job['id']}: the same tokens; {error:.1f} dB, log-mel spectra differ by {distance:.3f} dB")
            assert error < -30 and distance < 0.2
    return common, parted, len(sentences)


@pytest.mark.parametrize("fusion", [False, True])
def test_tokens_and_sound_against_upstream(engine, golden, front_end, fusion):
    """For single voices, and for fused ones"""
    results = [j for j in golden if (len(j["refs"]) > 1) == fusion]
    common, parted, n = agreement(engine, results, divided(results, front_end))
    print(f"{common} tokens in common, {parted} of {n} sentences part")
    assert n >= 9 and parted / common < 0.02  # upstream itself: 0.0034 per token, compared with exact arithmetic


def test_rules_of_the_master_branch(checkpoint, front_end):
    from itts.engine import Engine

    results = upstream_results("master")
    engine = Engine(MODEL, ASSETS, rules="master")
    try:
        common, parted, n = agreement(engine, results, divided(results, front_end))
        print(f"{common} tokens in common, {parted} of {n} sentences part")
        assert n >= 24 and parted / common < 0.02
    finally:
        engine.close()


def test_tokens_are_those_of_the_plain_model(engine, jobs, checkpoint, rounded):
    """Those that it would draw behind the same tokens, for all kinds of requests at once"""
    from itts.lm import pack
    from itts.rounding import names

    requests = [(engine.submit(**j), j) for j in jobs[:12]]
    for r, _ in requests:
        r.future.result(60)
    wait_until_idle(engine)
    with torch.inference_mode():
        plain = reference.GPT(checkpoint[0], rounded[1], rounded_cache=True)
        ten = {
            n: pack(checkpoint[0][n].T.cuda().float().contiguous(), 10)[1].T.contiguous()
            for n in names(24)
            if n != "mel_head.weight"
        }
        prompts = reference.GPT(checkpoint[0], ten, rounded_cache=True)
        wrong = total = 0
        for r, j in requests:
            conditions = engine._voice(j["recordings"]).conditions
            for ids, tokens in zip(engine.text(j["text"]), r.tokens):
                tokens, cache = tokens.tolist(), []
                prompt = plain.prompt(conditions, ids)
                prompts.run(prompt[:-1], cache)
                x = torch.cat([prompt[-1:], plain.speech(tokens[:-1], list(range(2, len(tokens) + 1)))])
                want, _ = reference.draw(
                    plain.logits(plain.run(x, cache)), reference.seen(tokens, list(range(len(prompt)))), j["seed"]
                )
                wrong += (want != torch.tensor(tokens, device="cuda")).sum().item()
                total += len(tokens)
                assert tokens[-1] == reference.STOP
        print(f"{wrong} of {total} tokens differ")
        assert total > 1500 and wrong < 0.01 * total


# ---- requests do not influence each other --------------------------------------------------------
def test_requests_do_not_influence_each_other(engine, jobs):
    """Not even in the last bit"""
    alone = [spoken(engine, **j) for j in jobs]
    requests = [engine.submit(**j) for j in jobs]
    together = [(r.future.result(60), [t.tolist() for t in r.tokens]) for r in requests]
    requests = []
    for j in jobs:
        requests.append(engine.submit(**j))
        time.sleep(0.007)
    later = [(r.future.result(60), [t.tolist() for t in r.tokens]) for r in requests]
    for a, b, c in zip(alone, together, later):
        assert a[1] == b[1] == c[1] and np.array_equal(a[0], b[0]) and np.array_equal(a[0], c[0])
    wait_until_idle(engine)


def test_seeds(engine, jobs):
    job = jobs[1]
    pcm = engine.synthesize(**job | dict(seed=8))
    assert np.array_equal(pcm, engine.synthesize(**job | dict(seed=8))) and np.array_equal(
        pcm, engine.synthesize(**job | dict(seed=8 + 2**64))
    )
    assert np.array_equal(engine.synthesize(**job | dict(seed=-2)), engine.synthesize(**job | dict(seed=2**64 - 2)))
    assert np.array_equal(pcm, engine.synthesize(**job | dict(seed=np.int32(8))))
    assert not np.array_equal(pcm, engine.synthesize(**job | dict(seed=9))) and not np.array_equal(
        pcm, engine.synthesize(**job | dict(seed=8 + 2**32))
    )
    for none in (None, -1):
        assert not np.array_equal(
            engine.synthesize(**job | dict(seed=none)), engine.synthesize(**job | dict(seed=none))
        )


def test_a_fusion_depends_on_all_of_its_voices(engine, voices):
    say = lambda *who: engine.synthesize(TEXTS[0], [recording(voices[i]) for i in who], seed=8)  # noqa: E731
    clips = [say(0), say(1), say(0, 1), say(0, 0, 1), say(0, 1, 2)]
    for i, a in enumerate(clips):
        for b in clips[:i]:
            assert len(a) != len(b) or not np.array_equal(a, b)
    assert (
        np.array_equal(clips[0], say(0)) and np.array_equal(clips[2], say(0, 1)) and np.array_equal(say(0, 0), clips[0])
    )


def test_pieces_arrive_in_order(engine, jobs):
    """What `heard` gets, together, is the clip"""
    pieces: list[np.ndarray] = []
    job = jobs[5] | dict(text=TEXTS[5] * 3)
    pcm = engine.submit(**job, heard=pieces.append).future.result(60)
    assert len(pieces) > 3 and np.array_equal(np.concatenate(pieces), pcm)

    def fail(_):
        raise RuntimeError("of the caller")

    with pytest.raises(RuntimeError, match="of the caller"):
        engine.submit(**job, heard=fail).future.result(60)
    assert engine.fatal is None and np.array_equal(engine.synthesize(**job), pcm)


def test_the_end_of_a_clip():
    from itts.engine import finish

    loud, quiet = np.full(5000, -3000, np.int16), np.full(5000, 999, np.int16)
    assert len(finish(loud)) == 5000 + 9600 and not finish(loud)[5000:].any()
    assert len(finish(np.concatenate([loud, quiet]))) == 10000 + 4600
    long = np.concatenate([loud, np.zeros(30000, np.int16)])
    assert finish(long) is long and len(finish(quiet)) == 5000 + 9600  # if nothing is loud, all of it counts as speech
    assert len(finish(np.full(10, -32768, np.int16))) == 10 + 9600  # its magnitude does not fit into int16


# ---- limits --------------------------------------------------------------------------------------
def test_the_length_of_a_sentence_is_limited(engine, jobs, monkeypatch):
    """What does not end by itself is spoken up to the limit, like in upstream"""
    whole = spoken(engine, **jobs[4])[1][0]
    monkeypatch.setattr(engine, "rules", dataclasses.replace(engine.rules, most=50))
    pcm, tokens = spoken(engine, **jobs[4])
    assert tokens == [whole[:50]] and 48 * 1024 <= len(pcm) <= 48 * 1024 + 9600


def test_long_texts(engine, voices):
    """More sentences than there are caches, each as long as a sentence can get"""
    pcm, tokens = spoken(
        engine,
        text="这是一个没有任何标点符号的很长很长的句子它一直说下去" * 60,
        recordings=[recording(voices[0])],
        seed=8,
    )
    assert (
        len(tokens) > 12
        and all(len(t) <= 768 for t in tokens)
        and len(pcm) == sum(len(t) - 2 for t in tokens) * 1024 + len(pcm) % 1024
    )
    wait_until_idle(engine)


def test_requests_that_cannot_be_served(engine, voices):
    from itts.engine import RequestError

    with pytest.raises(RequestError, match="nothing that can be spoken"):
        engine.synthesize("", [recording(voices[0])])
    with pytest.raises(RequestError, match="recording of the voice is missing"):
        engine.synthesize("你好。", [])
    with pytest.raises(OSError):
        engine.synthesize("你好。", [recording("/nowhere.wav")])
    for samples in (1023, 2_560_512):
        with pytest.raises(RequestError, match="too short or too long"):
            engine.synthesize("你好。", [(samples, lambda n=samples: (np.zeros((1, n), np.float32), 24000))])
    for seed in (8.0, "8"):
        with pytest.raises(TypeError):
            engine.synthesize("你好。", [recording(voices[0])], seed=seed)
    assert engine.fatal is None and idle(engine)


# ---- nothing is left behind ----------------------------------------------------------------------
def test_cancelled_requests_free_their_caches(engine, jobs):
    before = spoken(engine, **jobs[1])
    for delay in (0.0, 0.003, 0.01, 0.03, 0.08):
        requests = [engine.submit(**j) for j in jobs]
        time.sleep(delay)
        for r in requests[::2]:
            r.future.cancel()
        for r in requests[1::2]:
            assert len(r.future.result(30)) > 9600
        wait_until_idle(engine)
    after = spoken(engine, **jobs[1])
    assert after[1] == before[1] and np.array_equal(after[0], before[0])


def left(engine) -> int:
    """Passes of the decoder that have been submitted and are not known to be complete"""
    return sum(passes for _, passes in engine._flying) - engine._passed


def test_launches_may_end_at_any_moment(engine, jobs, monkeypatch):
    """Also while the GPU thread is busy with something else, between its look at what they have done and the next one.
    A sentence that nobody waits for any longer must not come back then, and the others need enough room"""
    from itts.engine import AHEAD, Pace

    long, short = jobs[4], jobs[2]
    want, most = spoken(engine, **short), (engine.lm.PT - 2) * 16
    admit, advance, launch, missing = engine._admit, engine._advance, engine.lm.launch, []

    def busy():
        if len(engine._flying) == AHEAD or often and engine._flying and left(engine) <= pace.left:
            engine.stream.synchronize()
        return admit()

    def leave():
        nonlocal shared
        done = advance()
        if done and len(engine._places) == 2 and all(engine._places):
            shared -= 1
            if shared == 0:
                requests[0].future.cancel()
        return done

    def watched(*args, positions, passes, **how):
        engine.stream.synchronize()
        for s in filter(None, engine._places):
            reach = s.length + (int(engine.state[s.slot]) & 0xFFFFFF) + passes * 9
            missing.append(min(reach, most) - positions)
        launch(*args, positions=positions, passes=passes, **how)

    monkeypatch.setattr(engine, "_admit", busy)
    monkeypatch.setattr(engine, "_advance", leave)
    # With some of these, the short one ends in the last launch that it shares
    for pace in (*(Pace(n, n) for n in (4, 5, 6, 7, 8)), Pace(4, 2), Pace(5, 2), Pace(3, 1)):
        monkeypatch.setattr("itts.engine.ALONE", pace)
        monkeypatch.setattr("itts.engine.SHARED", pace)
        for launches, always in itertools.product((1, 2, 3, 4), (False, True)):
            shared, often = launches, always
            requests = [engine.submit(**long), engine.submit(**short)]
            pcm = requests[1].future.result(20)
            assert [t.tolist() for t in requests[1].tokens] == want[1] and np.array_equal(pcm, want[0])
            requests[0].future.cancel()
            wait_until_idle(engine)
        with monkeypatch.context() as m:
            m.setattr(engine.lm, "launch", watched)
            engine.synthesize(**long)
    assert len(missing) > 80 and max(missing) <= 0


def test_what_comes_meanwhile_does_not_wait_long(engine, jobs, monkeypatch):
    """With several sentences, the launches of the decoder are short, and the next one is submitted late"""
    from itts.engine import ALONE, SHARED

    render, admit, launch, waiting, lengths = engine._render, engine._admit, engine.lm.launch, [], collections.Counter()

    def watched(stage):
        def run():
            before = left(engine)
            if done := stage():
                waiting.append(before)
            return done

        return run

    def counted(*args, passes, **how):
        lengths[passes] += 1
        launch(*args, passes=passes, **how)

    monkeypatch.setattr(engine.lm, "launch", counted)
    spoken(engine, **jobs[1])
    assert set(lengths) == {ALONE.passes}
    want = spoken(engine, **jobs[5])
    monkeypatch.setattr(engine, "_render", watched(render))
    monkeypatch.setattr(engine, "_admit", watched(admit))
    request = engine.submit(**jobs[5])
    others = []
    for i in range(60):
        time.sleep(0.003 + 0.0007 * (i % 8))
        others.append(engine.submit(**jobs[2] | dict(seed=i)))
    assert np.array_equal(request.future.result(30), want[0])
    for r in others:
        r.future.result(30)
    wait_until_idle(engine)
    print(f"{len(waiting)} times, {np.mean(waiting):.1f} passes were left; launches by length: {dict(lengths)}")
    assert lengths[SHARED.passes] > 20 and np.mean(waiting) < 1.5 * SHARED.passes


def test_recordings_of_abandoned_requests_are_not_kept(engine, jobs, monkeypatch):
    """They can take hundreds of megabytes"""
    from itts.engine import RequestError

    real, go, known = engine.encoder.mel, threading.Event(), set(engine._voices)

    def ask(names: str, **changes):
        recordings = [(("abandoned", n), jobs[0]["recordings"][0][1]) for n in names]
        return engine.submit(**jobs[0] | dict(recordings=recordings) | changes)

    with monkeypatch.context() as m:
        m.setattr(engine.encoder, "mel", lambda *a: (go.wait(20), real(*a))[1])
        for names in ("a", "bcd", "bcd", "e"):
            ask(names).future.cancel()
        with pytest.raises(RequestError):
            ask("f", text="")
        go.set()
        wait_until_idle(engine)
    assert set(engine._voices) == known
    assert len(ask("a").future.result(20)) > 24000 and len(engine._voices) == len(known) + 1


def test_a_recording_is_not_kept_if_another_request_was_faster(engine, voices, monkeypatch):
    """While a request reads the recordings of a fusion, another one asks for the same fusion.  A third one, which is
    abandoned, makes the engine forget one of the recordings, so that the first one brings it again"""
    (_, a), (_, b) = recording(voices[0]), recording(voices[1])
    real, go = engine.encoder.mel, threading.Event()

    def slowly():
        others = [engine.submit(TEXTS[2], r, seed=8) for r in ([("a", a), ("b", b)], [("a", a)])]
        others[1].future.cancel()
        go.set()
        others[0].future.result(20)
        assert "a" not in engine._voices
        return a()

    with monkeypatch.context() as m:
        m.setattr(engine.encoder, "mel", lambda *sound: (go.wait(20), real(*sound))[1])
        assert len(engine.synthesize(TEXTS[2], [("a", slowly), ("b", b)], seed=8)) > 9600
    wait_until_idle(engine)
    assert all(v.sound is None and v.bias is not None for v in engine._voices.values())


def test_recordings_of_simultaneous_fusions_are_remembered(engine, voices):
    """Two requests bring the same new recordings at the same time.  The engine needs them only once"""
    (_, a), (_, b) = recording(voices[2]), recording(voices[3])
    both, before = threading.Barrier(2), engine.counters["recordings"]
    fusion = [("c", lambda: (both.wait(20), a())[1]), ("d", b)]
    with cf.ThreadPoolExecutor(2) as pool:
        sounds = [pool.submit(engine.synthesize, TEXTS[2], fusion, seed=8) for _ in range(2)]
        assert np.array_equal(sounds[0].result(20), sounds[1].result(20))
    wait_until_idle(engine)
    assert {"c", "d"} <= engine._voices.keys() and engine.counters["recordings"] == before + 2


def test_sound_is_released_at_once(engine, jobs):
    from itts.engine import Request, RequestError

    with cycles(lambda o: isinstance(o, (Request, cf.Future))) as found:
        engine.synthesize(**jobs[0])
        with pytest.raises(RequestError):
            engine.synthesize(**jobs[0] | dict(text=""))
        engine.submit(**jobs[0]).future.cancel()
        wait_until_idle(engine)
    assert not found


def test_memory_of_unusual_requests_is_given_back(engine, voices, monkeypatch):
    from itts.engine import SPARE_MEMORY

    usual, noise = engine._usual_memory, np.random.default_rng(0).normal(0, 0.05, (2, 100 * 48000)).astype(np.float32)
    assert len(engine.synthesize(TEXTS[0], [("a long recording", lambda: (noise, 48000))], seed=8)) > 9600
    grown = torch.cuda.memory_reserved()
    monkeypatch.setattr("itts.engine.IDLE_SECONDS", 0.2)
    # With this request the shorter time takes effect
    assert len(engine.synthesize(TEXTS[0], [recording(voices[0])], seed=8)) > 9600
    time.sleep(1)
    left, limit = torch.cuda.memory_reserved(), usual + SPARE_MEMORY
    print(f"GiB reserved: {usual / 2**30:.2f}, then {grown / 2**30:.2f}, idle {left / 2**30:.2f}")
    assert left <= limit < grown and engine._usual_memory == left


def test_page_locked_memory_is_given_back(engine, monkeypatch):
    from itts.engine import SPARE_MEMORY

    noise = np.random.default_rng(0).normal(0, 0.05, (2, 40 * 48000)).astype(np.float32)
    many = [(("much", i), lambda: (noise, 48000)) for i in range(12)]
    taken = lambda: torch.cuda.host_memory_stats()["reserved_bytes.current"]  # noqa: E731
    assert len(engine.synthesize(TEXTS[2], many, seed=8)) > 9600
    grown = taken()
    monkeypatch.setattr("itts.engine.IDLE_SECONDS", 0.2)
    assert len(engine.synthesize(TEXTS[2], many[:1], seed=8)) > 9600
    time.sleep(1)
    print(f"MiB of page-locked memory: {grown / 2**20:.0f}, idle {taken() / 2**20:.0f}")
    assert taken() <= SPARE_MEMORY < grown


def test_without_page_locked_memory(engine, jobs, monkeypatch):
    """There is not much of it under WSL"""
    new = lambda name: jobs[2] | dict(recordings=[((name, i), r) for i, (_, r) in enumerate(jobs[2]["recordings"])])  # noqa: E731
    real, refused, expected = torch.empty, [], engine.synthesize(**new("before"))

    def empty(*shape, pin_memory=False, **how):
        if pin_memory:
            refused.append(shape)
            raise RuntimeError("CUDA error: out of memory")
        return real(*shape, **how)

    monkeypatch.setattr(torch, "empty", empty)
    assert np.array_equal(engine.synthesize(**new("after")), expected) and len(refused) > 4


def test_usual_recordings_need_no_more_memory(engine):
    """While a request waits, the driver can take longer to provide memory than the GPU for a whole sentence"""
    wait_until_idle(engine)
    engine._voices.clear()
    engine._reserve()
    rng, taken = np.random.default_rng(0), torch.cuda.memory_stats()["num_device_alloc"]
    for i in range(80):
        recordings = []
        for k in range(rng.choice([1, 1, 2, 5])):
            rate = int(rng.choice([16000, 22050, 24000, 44100, 48000]))
            shape = int(rng.integers(1, 3)), int(rate * rng.uniform(1, 20))
            sound = rng.normal(0, 0.05, shape).astype(np.float32), rate
            recordings.append((("noise", i, k), lambda sound=sound: sound))
        assert len(engine.synthesize(TEXTS[2], recordings, seed=8))
    assert torch.cuda.memory_stats()["num_device_alloc"] == taken


def test_voices_are_remembered_but_not_forever(engine, voices, monkeypatch):
    engine._voices.clear()
    counted, before = [], engine.counters["recordings"]

    def read(path):
        name, load = recording(path)
        return name, lambda: (counted.append(name), load())[1]

    engine.synthesize(TEXTS[2], [read(voices[0])], seed=1)
    engine.synthesize(TEXTS[2], [read(voices[0]), read(voices[1])], seed=1)
    engine.synthesize(TEXTS[2], [read(voices[1]), read(voices[0])], seed=1)
    assert counted == voices[:2] and engine.counters["recordings"] - before == 2 and len(engine._voices) == 4
    assert not any(v.parts for v in engine._voices.values())  # otherwise a fusion would keep voices that are forgotten
    monkeypatch.setattr(engine, "_voices_max", 2)
    engine.synthesize(TEXTS[2], [read(voices[2])], seed=1)
    engine.synthesize(TEXTS[2], [read(voices[0])], seed=1)
    assert counted == [*voices[:3], voices[0]] and len(engine._voices) == 2


# ---- trouble -------------------------------------------------------------------------------------
def test_a_new_voice_does_not_exceed_the_time_limit(engine, jobs, monkeypatch):
    from itts.engine import Unavailable

    good, real, go = jobs[0], engine.encoder.mel, threading.Event()
    with monkeypatch.context() as m:
        m.setattr(engine.encoder, "mel", lambda *a: (go.wait(20), real(*a))[1])
        start = time.monotonic()
        with pytest.raises(Unavailable, match="longer than 0.3 s"):
            engine.synthesize(**good | dict(recordings=[("new", good["recordings"][0][1])]), timeout=0.3)
        assert time.monotonic() - start < 5
        go.set()
    assert len(engine.synthesize(**good)) > 24000
    wait_until_idle(engine)


@pytest.mark.parametrize("part", ["mel", "conditioning", "speaker"])
def test_a_hang_is_noticed_even_while_a_voice_is_computed(engine, jobs, monkeypatch, part):
    good, real, go = jobs[0], getattr(engine.encoder, part), threading.Event()
    monkeypatch.setattr(engine.encoder, part, lambda *a: (go.wait(20), real(*a))[1])
    assert engine.trouble(0.2) is None
    with cf.ThreadPoolExecutor(1) as pool:
        answer = pool.submit(
            engine.synthesize, **good | dict(recordings=[(f"new to {part}", good["recordings"][0][1])])
        )
        time.sleep(0.5)
        assert "no progress" in engine.trouble(0.2)
        go.set()
        assert len(answer.result(20)) > 24000
    assert engine.trouble(0.2) is None
    wait_until_idle(engine)


@pytest.mark.parametrize("part, others", [("_advance", True), ("_render", False)])
def test_a_hang_is_noticed_even_if_all_clients_leave(engine, jobs, monkeypatch, part, others):
    """With and without others who try it, too, and give up soon."""
    good, reports = jobs[0], []
    engine.synthesize(**good)
    busy, x, real, end = torch.cuda.Stream(), torch.eye(8192, device="cuda"), getattr(engine, part), None

    def blocked(*args):  # the engine's work has to wait for products that take about two seconds
        nonlocal x, end
        if end is None and (part == "_advance" or engine._spoken):
            busy.wait_stream(engine.stream)  # nothing may run next to a graph, see cuda.Graph
            with torch.cuda.stream(busy):
                for _ in range(150):
                    x = x @ x
            end = busy.record_event()
        if end is not None:
            engine.stream.wait_event(end)
        return real(*args)

    with monkeypatch.context() as m:
        m.setattr(engine, part, blocked)
        request = engine.submit(**good)
        while not (end and (any(engine._places) if part == "_advance" else engine._rendering)):
            time.sleep(0.001)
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
    assert len(late) > 5 and all(late), reports
    wait_until_idle(engine)
    assert engine.trouble(0.2) is None and len(engine.synthesize(**good)) > 24000


@pytest.mark.parametrize("part", ["_render", "_advance"])
def test_a_blocked_call_is_noticed_even_if_all_clients_leave(engine, jobs, monkeypatch, part):
    """What the GPU thread is busy with at the moment is in none of the queues."""
    there, go, real = threading.Event(), threading.Event(), getattr(engine, part)

    def blocked():
        if part == "_advance" and any(engine._places) or engine._spoken:
            there.set()
            go.wait(20)
        return real()

    with monkeypatch.context() as m:
        m.setattr(engine, part, blocked)
        request = engine.submit(**jobs[4])
        assert there.wait(20)
        request.future.cancel()
        time.sleep(0.5)
        report = engine.trouble(0.3)
        go.set()
    wait_until_idle(engine)
    assert "no progress" in report and engine.trouble(0.3) is None


def test_a_sound_that_is_not_delivered_is_noticed(engine, jobs):
    """The thread that delivers it hangs, while the other one goes on with new requests"""
    go, requests, end = threading.Event(), [], time.monotonic() + 5
    requests.append(engine.submit(**jobs[0], heard=lambda _: go.wait(20)))
    while not (trouble := engine.trouble(0.5)) and time.monotonic() < end:
        requests.append(engine.submit(**jobs[0]))
        time.sleep(0.05)
    go.set()
    assert all(len(r.future.result(20)) > 24000 for r in requests)
    assert trouble and "no progress" in trouble and engine.trouble(0.5) is None
    wait_until_idle(engine)


def test_impatient_clients_are_not_a_hang(engine, jobs):
    """They give up before anything is complete and try again at once, so there is always something to do"""
    waiting, end = collections.deque(), time.monotonic() + 1.5
    while time.monotonic() < end:
        waiting.append(engine.submit(**jobs[4]))
        time.sleep(0.01)
        if len(waiting) == 4:
            waiting.popleft().future.cancel()
        assert engine.trouble(0.5) is None
    for r in waiting:
        r.future.cancel()
    wait_until_idle(engine)


def test_a_request_after_a_long_pause_is_not_a_hang():
    """Not even if it arrives at the very moment in which somebody asks."""
    from itts.engine import Engine

    class Idle:
        fatal, progress, _rendering = None, time.monotonic() - 100, ()

        def _outstanding(self):
            self.progress = time.monotonic()
            return True

    assert Engine.trouble(Idle(), 30) is None


@pytest.mark.parametrize("part", ["mel", "conditioning", "speaker", "late speaker"])
@pytest.mark.parametrize(
    "error",
    [
        torch.cuda.OutOfMemoryError("CUDA out of memory. Tried to allocate 2.00 GiB."),
        RuntimeError("cuFFT error: CUFFT_ALLOC_FAILED"),
        RuntimeError("Unable to find a valid cuDNN algorithm to run convolution"),
    ],
)
def test_lack_of_memory_is_the_problem_of_one_request(engine, jobs, monkeypatch, error, part):
    from itts.engine import Unavailable

    def fail(*_):
        partly = torch.empty(1 << 30, dtype=torch.uint8, device="cuda")  # noqa: F841 - the traceback refers to it
        raise error

    good, other = jobs[0], jobs[1]
    expected = [engine.synthesize(**j) for j in (good, other)]
    torch.cuda.empty_cache()
    before, characterise = torch.cuda.memory_reserved(), engine._characterise
    engine._voices.pop(good["recordings"][0][0])
    with monkeypatch.context() as m, cf.ThreadPoolExecutor(1) as pool:
        m.setattr(engine.encoder, part.split()[-1], fail)
        if "late" in part:  # when the sentence is rendered, instead of while it is decoded
            m.setattr(engine, "_characterise", lambda voice=None: characterise(voice) if voice else False)
        unaffected = pool.submit(engine.synthesize, **other)
        with pytest.raises(Unavailable, match="out of GPU memory"):
            engine.synthesize(**good)
        assert np.array_equal(unaffected.result(), expected[1])
    assert torch.cuda.memory_reserved() < before + (1 << 29)  # others need it, too
    assert engine.fatal is None and np.array_equal(engine.synthesize(**good), expected[0])
    wait_until_idle(engine)


@pytest.mark.parametrize("part", ["mel", "speaker", "_advance", "_render", "_admit"])
def test_other_errors_of_the_gpu_are_final(checkpoint, jobs, monkeypatch, part):
    """Nobody is left waiting, whatever stage the requests are in."""
    from itts.engine import Engine, Unavailable

    engine, work = Engine(MODEL, ASSETS, warm_up=False), jobs[:6]

    def fail(*_):
        time.sleep(0.2)  # until all requests are there
        raise RuntimeError("CUDA error: unspecified launch failure")

    def ask(i):
        with pytest.raises(Unavailable, match=r"the engine stopped.*launch failure"):
            engine.synthesize(**work[i], timeout=10)

    monkeypatch.setattr(engine if part.startswith("_") else engine.encoder, part, fail)
    with cf.ThreadPoolExecutor(len(work)) as pool:
        list(pool.map(ask, range(len(work))))
    assert "launch failure" in engine.trouble(60) and not engine._open
    with pytest.raises(Unavailable, match="not running"):
        engine.submit(**work[0])
    engine.close()


@pytest.mark.parametrize("kernel", [0, 1])
def test_nothing_is_delivered_after_an_error_in_a_kernel(checkpoint, jobs, kernel):
    """It goes on when a barrier was not reached in time, but what it computes then is worth nothing"""
    from itts.engine import Engine, Unavailable

    engine = Engine(MODEL, ASSETS, warm_up=False)
    engine.synthesize(**jobs[0])
    engine.errors[kernel][0] = 1
    with pytest.raises(Unavailable, match=r"the engine stopped.*barrier"):
        engine.synthesize(**jobs[0], timeout=10)
    assert "barrier" in engine.trouble(60)
    engine.close()


def test_closing(checkpoint, jobs):
    """Everybody gets an answer, and nothing is left running."""
    from itts.engine import Engine, Unavailable

    engine, work = Engine(MODEL, ASSETS, warm_up=False), jobs[5] | dict(text=TEXTS[5] * 3)
    engine.synthesize(**work)
    requests = [engine.submit(**work) for _ in range(4)]
    while not any(engine._places):
        time.sleep(0.001)
    engine.close()
    for r in requests:
        with pytest.raises(Unavailable, match="shutting down"):
            r.future.result(0)
    assert engine.stream.query() and not any(t.is_alive() for t in engine._threads)


def test_a_smaller_card_is_refused(monkeypatch):
    """It would hang otherwise."""
    from itts.engine import Engine

    card = type("Card", (), dict(multi_processor_count=114))  # an RTX 4090 D
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _: card)
    with pytest.raises(RuntimeError, match="needs a GPU with 128 SMs.*114"):
        Engine("nowhere", "nowhere")


def test_everything_runs_on_one_stream(engine, jobs):
    """See cuda.Graph."""
    job = jobs[0] | dict(recordings=[("newest", jobs[0]["recordings"][0][1])])  # with the analysis of a new voice
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as profile:
        engine.synthesize(**job)
        wait_until_idle(engine)
    events = [e for e in profile.profiler.kineto_results.events() if e.device_type() == torch.profiler.DeviceType.CUDA]
    kernels = collections.Counter(
        (e.device_resource_id(), e.name()) for e in events if e.duration_ns() and "wait" not in e.name().lower()
    )
    streams = collections.Counter(stream for stream, _ in kernels.elements())
    print(streams, [k for k in kernels if k[0] != streams.most_common(1)[0][0]])
    assert len(streams) == 1 and sum(streams.values()) > 100
