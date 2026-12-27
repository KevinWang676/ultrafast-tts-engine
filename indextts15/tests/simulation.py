"""The scheduler on a simulated GPU, for orders of events that are too rare for a test on a card.

The code of itts/engine.py is the real one, with its two threads, and clients submit and cancel requests.  What belongs
to the GPU is a model: its kernels compute nothing but hashes of what they read, and check all that the real ones rely
on.  Only one thread runs at a time.  Who goes on is drawn at every line of engine.py, and before anybody looks at
something that the GPU changes.  The GPU takes part in that: its turn is one pass of the language model, or one other
operation.  So every order of events can occur, and a seed repeats it.

    python -m tests.simulation SECONDS [FIRST_SEED]
"""

from __future__ import annotations

import collections
import concurrent.futures as cf
import contextlib
import dataclasses
import functools
import hashlib
import importlib.util
import itertools
import logging
import math
import random
import sys
import threading
import time
import types
from collections.abc import Callable

import numpy as np
import torch

from itts import cuda, lm
from itts.lm import PLACES, START, START_TEXT, STOP_TEXT, V
from itts.voice import CONDITIONS

# A copy of the module, in which the modules that it uses are replaced (Simulation._stand_ins).  An engine that runs in
# the same process does not notice that
_spec = importlib.util.spec_from_file_location("itts.simulated", importlib.util.find_spec("itts.engine").origin)
engine = sys.modules[_spec.name] = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(engine)

STOP = 8193  # the token that ends a sentence
HOP = 8  # samples of a token; it does not matter here
PASS, OTHER = 6e-4, 2e-4  # seconds that a pass of the language model takes, and anything else


class Wrong(AssertionError):
    """A result that is not right, or something that the GPU would not forgive"""


class Over(Exception):
    """Ends the threads when a run is over"""


def need(ok, *what) -> None:
    if not ok:
        raise Wrong(" ".join(map(str, what)))


@functools.lru_cache(1 << 20)
def digest(*x) -> int:
    """A number that stands for x, the same one in every process"""
    return int.from_bytes(hashlib.blake2b(repr(x).encode(), digest_size=7).digest(), "little")


# ---- threads that take turns ---------------------------------------------------------------------
class Turns:
    """The threads, the GPU and the clock"""

    def __init__(self, seed: int, line: float, look: float, gpu: float):
        """How likely it is that somebody else goes on: at a line of engine.py, and before a look at what the GPU
        changes.  gpu: how often this is the GPU, compared with a thread"""
        self.random, self.line, self.glance, self.gpu = random.Random(seed), line, look, gpu
        self.stream, self.now = Stream(self), 1000.0
        self.threads: list[Thread] = []
        self.running: Thread | None = None
        self.over, self.error = False, None
        self._ended = threading.Semaphore(0)

    def run(self) -> None:
        """Until all threads have ended"""
        self._next()
        self._ended.acquire()
        for t in self.threads:
            t.thread.join(10)
        if self.error:
            raise self.error

    def give_way(self) -> None:
        self._pause(lambda: True, math.inf)

    def look(self) -> None:
        if self.running and self.random.random() < self.glance:
            self.give_way()

    def wait(self, ready: Callable[[], object], until: float = math.inf) -> bool:
        """The running thread waits until ready(), or until the clock shows `until`"""
        while not ready() and self.now < until:
            self._pause(ready, until)
        return bool(ready())

    def sleep(self, seconds: float) -> None:
        self.wait(lambda: False, self.now + seconds)

    def stop(self, error: BaseException | None = None) -> None:
        self.error, self.over, self.running = self.error or error, True, None
        for t in self.threads:
            t.turn.release()
        self._ended.release()

    def _pause(self, ready, until) -> None:
        if self.over:
            raise Over
        me = self.running
        me.ready, me.until = ready, until
        self._next()
        me.turn.acquire()
        if self.over:
            raise Over

    def _next(self) -> None:
        """Draws who goes on, until it is a thread: the GPU needs none"""
        self.running = None  # nobody interrupts this
        while not self.over:
            able = [t for t in self.threads if not t.ended and (t.until <= self.now or t.ready())]
            weights = [t.weight for t in able]
            if self.stream.busy:
                able, weights = [*able, None], [*weights, self.gpu]
            if able:
                chosen = self.random.choices(able, weights)[0]
                if chosen:
                    self.running = chosen
                    return chosen.turn.release()
                try:
                    self.stream.step()
                except BaseException as exc:
                    self.stop(exc)
            elif all(t.ended for t in self.threads):
                self.stop()
            else:  # nothing happens until somebody's time is over
                self.now = min(t.until for t in self.threads if not t.ended)
                if self.now == math.inf:
                    left = [t.name for t in self.threads if not t.ended]
                    self.stop(Wrong(f"everybody waits for somebody else: {left}"))


class Thread:
    """threading.Thread, but it only runs when it is its turn"""

    def __init__(self, turns: Turns, target: Callable[[], None], name: str = "", daemon=True, weight: float = 1.0):
        self.turns, self.target, self.name, self.weight = turns, target, name, weight
        self.turn, self.ended = threading.Semaphore(0), False
        self.ready, self.until = lambda: True, math.inf
        self.thread = threading.Thread(target=self._run, name=name, daemon=True)

    def start(self) -> None:
        self.turns.threads.append(self)
        self.thread.start()

    def join(self) -> None:
        self.turns.wait(lambda: self.ended)

    def _run(self) -> None:
        self.turn.acquire()
        try:
            if not self.turns.over:
                sys.settrace(self._trace)
                self.target()
        except Over:
            return
        except BaseException as exc:
            sys.settrace(None)
            return self.turns.stop(exc)
        finally:
            sys.settrace(None)
        self.ended = True
        self.turns._next()

    def _trace(self, frame, event, arg):
        return self._at_line if frame.f_code.co_filename == engine.__file__ else None

    def _at_line(self, frame, event, arg):
        if event == "line" and self.turns.running is self and self.turns.random.random() < self.turns.line:
            self.turns.give_way()
        return self._at_line


class Lock:
    """threading.Lock"""

    def __init__(self, turns: Turns):
        self.turns, self.owner = turns, None

    def __enter__(self):
        need(self.owner is not self.turns.running, "a thread waits for itself")
        self.turns.look()
        self.turns.wait(lambda: self.owner is None)
        self.owner = self.turns.running

    def __exit__(self, *_):
        self.owner = None
        self.turns.look()


class Condition(Lock):
    """threading.Condition"""

    def __init__(self, turns: Turns):
        super().__init__(turns)
        self.asleep: list[Thread] = []

    def wait_for(self, predicate, timeout: float):
        me, until = self.turns.running, self.turns.now + timeout
        while not (result := predicate()) and self.turns.now < until:
            self.asleep.append(me)
            self.owner = None
            if not self.turns.wait(lambda: me not in self.asleep, until):
                self.asleep.remove(me)
            self.turns.wait(lambda: self.owner is None)
            self.owner = me
        return result

    def notify(self) -> None:
        need(self.owner is self.turns.running, "notify without the lock")
        del self.asleep[:1]


class Queue:
    """queue.SimpleQueue"""

    def __init__(self, turns: Turns):
        self.turns, self.items = turns, collections.deque()

    def put(self, x) -> None:
        self.items.append(x)
        self.turns.look()

    def get(self):
        self.turns.wait(lambda: self.items)
        return self.items.popleft()


class Future(cf.Future):
    """With a hash that is the same in every process.  Sets keep their order then, so that a seed repeats a run"""

    numbers = itertools.count()

    def __init__(self):
        super().__init__()
        self.number = next(self.numbers)

    def __hash__(self) -> int:
        return self.number


engine.Request.__hash__ = lambda request: hash(request.future)


class Readers:
    """concurrent.futures.ThreadPoolExecutor, one after another"""

    def __init__(self, *_):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *_):
        pass

    def map(self, f, items):
        return map(f, items)


# ---- the GPU -------------------------------------------------------------------------------------
class Stream:
    """torch.cuda.Stream.  An operation is a function; a generator yields the seconds that each of its parts takes"""

    def __init__(self, turns: Turns):
        self.turns, self.queue, self.now = turns, collections.deque(), None
        self.submitted = self.done = 0
        self.late: list[tuple[np.ndarray, tuple, int]] = []  # what the host cannot see yet
        self.broken = False

    @property
    def busy(self) -> bool:
        return not self.broken and (self.now is not None or bool(self.queue))

    def submit(self, operation: Callable) -> None:
        self.check()
        self.queue.append(operation)
        self.submitted += 1

    def step(self) -> None:
        if self.turns.random.random() < 0.5:
            self.arrive()
        if self.now is None:
            self.now = iter(self.queue.popleft()() or ())
        took = next(self.now, None)
        self.turns.now += took or OTHER
        if took is None:
            self.arrive()
            self.now, self.done = None, self.done + 1

    def write(self, memory: np.ndarray, at: tuple, value: int) -> None:
        """To the memory of the host.  Other words may overtake it, but not the end of the operation"""
        self.late.append((memory, at, value))
        if self.turns.random.random() < 0.8:
            self.arrive()

    def arrive(self) -> None:
        for memory, at, value in self.late:
            memory[at] = value
        self.late.clear()

    def check(self) -> None:
        """After an error, every call fails"""
        if self.broken:
            raise cuda.CudaError("CUDA error: an illegal memory access was encountered")

    def record_event(self) -> Event:
        self.check()
        event = Event()
        event.record(self)
        return event

    def query(self) -> bool:
        self.turns.look()
        self.check()
        return self.done == self.submitted

    def synchronize(self) -> None:
        self.record_event().synchronize()


class Event:
    """torch.cuda.Event"""

    def __init__(self, blocking: bool = True):
        pass

    def record(self, stream: Stream) -> None:
        self.stream, self.at = stream, stream.submitted

    def query(self) -> bool:
        self.stream.turns.look()
        self.stream.check()
        return self.stream.done >= self.at

    def synchronize(self) -> None:
        self.stream.turns.wait(lambda: self.stream.broken or self.stream.done >= self.at)
        self.stream.check()


class Words:
    """Memory of the host that the GPU writes to"""

    def __init__(self, turns: Turns, *shape: int):
        self.turns, self.real = turns, np.zeros(shape, np.int64)

    def numpy(self) -> Words:
        return self

    def __getitem__(self, i):
        self.turns.look()
        return self.real[i]

    def __setitem__(self, i, x) -> None:
        self.real[i] = x


class Memory:
    """Of the GPU: only operations of the stream read or write it"""

    def __init__(self, stream: Stream, n: int):
        self.stream, self.real = stream, [None] * n

    def __setitem__(self, part: slice, x) -> None:
        def copy() -> None:
            need(x is not None, "something is copied that is not known")
            for k, i in enumerate(range(len(self.real))[part]):
                self.real[i] = digest(x, k)

        self.stream.submit(copy)

    def __getitem__(self, part: slice) -> Callable[[], list]:
        return lambda: self.real[part]


@dataclasses.dataclass(eq=False)
class Sequence:
    slot: int
    most: int
    prompt: tuple[int, ...]  # what the cache contains
    seed: int
    n: int = 0
    state: int = 0  # 1: it has ended by itself, 2: it has `most` tokens


class Decoder(lm.LM):
    """`launch` is the real one.  Its kernel (kernels/lm.cu) finds the sequences where the launch before has left them,
    or begins new ones, and each pass appends one to nine tokens to every sequence"""

    def __init__(self, stream: Stream, slots: int, positions: int, tokens: int, lucky: float):
        self.stream, self.slots, self.tokens, self.lucky = stream, slots, tokens, lucky
        self.PT = positions // 16 + 2
        self.tiles, self.chunk, self.warps, self.batch, self.launches = 4, lm.CHUNK[8], lm.WARPS + 2, 3, 0
        self.mod = {f"lm_pass_{tiles}": self._kernel for tiles in (1, 2, 4)}
        self.h_state, self.h_out = Words(stream.turns, slots), Words(stream.turns, slots, lm.OUT)
        self.h_error = Words(stream.turns, 1)
        self.cache: list[dict[int, int]] = [{} for _ in range(slots)]  # position: what is there
        self.left: list[Sequence] = []  # by the last launch, and at which row each of them begins
        self.begins: dict[int, Sequence] = {}

    def launch(self, stream, rows, **how) -> None:
        self._sees = -(-how["positions"] // 16) + 2  # tiles for which the attention has room
        super().launch(stream, rows, **how)

    def _kernel(self, stream, blocks, threads, a, origin, shared) -> None:
        need(shared <= lm.SHARED, "more shared memory than there is")
        stream.submit(functools.partial(self._run, a, origin, self._sees))

    def _run(self, a, origin, sees: int):
        sequences = [self._load(a, origin, s) for s in range(a.S)]
        going = [q for q in sequences if not q.state]
        need(len({q.slot for q in going}) == len(going), "two sentences in the same cache")
        need(len(set(sequences)) == a.S, "a sentence has two places")
        draw = self.stream.turns.random
        for _ in range(a.passes):
            if not going:
                break
            yield PASS
            for q in going:
                here = len(q.prompt) + q.n
                need((here + 15) // 16 + 1 <= sees, "the attention gets less memory than it needs")
                need(here <= (self.PT - 2) * 16, "a sentence is longer than its cache")
                guessed = min(a.R, a.depth + 1)
                for _ in range(guessed if draw.random() < self.lucky else draw.randint(1, guessed)):
                    token = spoken(q.prompt, q.seed, self.tokens, q.n) if not self.h_error.real[0] else 0
                    self.stream.write(self.h_out.real, (q.slot, q.n), token + 1)
                    q.n += 1
                    q.state = 1 if token == STOP else 2 if q.n >= q.most else 0
                    if q.state:
                        break
                self.h_state.real[q.slot] = q.n | q.state << 24
            going = [q for q in going if not q.state]
        self.left, self.begins = sequences, {s * a.R: q for s, q in enumerate(sequences) if not q.state}

    def _load(self, a, origin, s: int) -> Sequence:
        place = origin.from_[s]
        if place >= PLACES:
            q = origin.start[place - PLACES]
            prompt = tuple(map(self.cache[q.slot].get, range(q.len)))
            need(None not in prompt, "a prompt is not complete")
            need(not (self.h_state.real[q.slot] or self.h_out.real[q.slot].any()), "words of the last one are left")
            return Sequence(q.slot, q.most, prompt, q.seed[0] | q.seed[1] << 32)
        need(0 <= place < len(self.left), "a place that the launch before did not have")
        q = self.left[place]
        if not q.state:
            need(self.begins.get(place * a.before) is q, "a sentence gets the rows of another one")
            now = tuple(map(self.cache[q.slot].get, range(len(q.prompt))))
            need(now == q.prompt, "somebody has written into the cache of a sentence")
        return q


class Rows:
    """rows.Rows: a cache of its own, and vectors that depend on all that a row sees in it"""

    tiles = 48

    def __init__(self, decoder: Decoder, vectors: int, latents: int):
        stream = self.stream = decoder.stream
        self.decoder, self.h_error = decoder, Words(stream.turns, 1)
        self.buf = {"upload": Memory(stream, vectors), "latent": Memory(stream, latents)}
        self.cache: list[dict[int, int]] = [{} for _ in range(decoder.slots)]
        self.last: list[int | None] = []  # what the last run has computed

    def run(self, stream: Stream, rows: np.ndarray, positions: int, decoder: bool = False) -> None:
        rows = rows.copy()
        need(len(rows) <= self.tiles * 8 and len(rows) % 8 == 0, "a wrong number of rows")
        need(positions >= rows["limit"].max(), "rows that see more than there is room for")
        for tile in rows["slot"].reshape(-1, 8):
            need(len({*tile} - {-1}) == 1, "a tile that does not belong to one sentence")
        rows = [tuple(int(r[n]) for n in ("slot", "tok", "pos", "at", "limit")) for r in rows]

        def compute() -> None:
            for slot, tok, pos, at, _ in rows:
                if slot >= 0:
                    need(at < (self.decoder.PT - 2) * 16, "a row behind the end of the cache")
                    vector = self.buf["upload"].real[-1 - tok] if tok < 0 else digest(tok, pos)
                    self.cache[slot][at] = vector
                    if decoder:
                        self.decoder.cache[slot][at] = vector
            self.last = [sees(self.cache[slot], limit) if slot >= 0 else None for slot, *_, limit in rows]

        stream.submit(compute)

    def latents(self, stream: Stream, first: int, count: int, to: int) -> None:
        def copy() -> None:
            need(None not in self.last[first : first + count], "latent vectors of rows that are empty")
            self.buf["latent"].real[to : to + count] = self.last[first : first + count]

        stream.submit(copy)


class Vocoder:
    """vocoder.Vocoder: noise that depends on the voice and on all latent vectors"""

    def __init__(self, stream: Stream, tokens: int, afford: Callable[[], None]):
        self.stream, self.tokens, self.afford = stream, tokens, afford
        self.pcm, self.sound = Memory(stream, tokens * HOP), None

    def voice(self, speaker):
        self.afford()
        return ("for the vocoder", speaker)

    def __call__(self, latents, voices) -> list[int]:
        (read,), (bias,) = latents, voices

        def compute() -> None:
            vectors = read()
            need(0 < len(vectors) <= self.tokens and bias, "a sentence without tokens or voice")
            self.pcm.real[: len(vectors) * HOP] = noise(bias, vectors)

        self.stream.submit(compute)
        return [0, HOP * len(read())]


class Host:
    """What cuda.page_locked returns: page-locked memory, or, if there is none left, ordinary memory"""

    def __init__(self, stream: Stream, ordinary: bool, n: int):
        self.stream, self.ordinary, self.real = stream, ordinary, np.zeros(n, np.int16)

    def copy_(self, read: Callable[[], list], non_blocking: bool) -> Host:
        self.stream.submit(lambda: self.real.__setitem__(slice(None), read()))
        if self.ordinary:
            self.stream.synchronize()
        return self

    def __len__(self) -> int:
        return len(self.real)

    def numpy(self) -> np.ndarray:
        return self.real


# ---- what a request has to give ------------------------------------------------------------------
def sees(cache, limit: int) -> int:
    """What a position computes that sees so much of the cache"""
    return hash(tuple(map(cache.__getitem__, range(limit))))  # (of numbers: the same in every process)


def spoken(prompt: tuple[int, ...], seed: int, tokens: int, n: int) -> int:
    """The token n of a sentence, which has at most `tokens`"""
    sentence = hash((prompt, seed))
    return STOP if n == sentence % tokens else digest(sentence, n) % 8000


def noise(bias, vectors: list) -> np.ndarray:
    seed = digest(bias, *vectors)
    return np.random.default_rng(seed).integers(1000, 30000, len(vectors) * HOP).astype(np.int16)


def expected(rules: engine.Rules, ids: list[int], conditions, speaker, seed: int, tokens: int):
    """-> tokens and samples of a sentence; nothing instead of the samples if it has too few tokens"""
    prompt = [digest(conditions, k) for k in range(CONDITIONS)]
    prompt += [digest(V + t, i) for i, t in enumerate([START_TEXT, *ids, STOP_TEXT])]
    seen = tuple(prompt if rules.stop_text else prompt[:-1])
    most, drawn = min(rules.positions - len(seen) - 1, rules.most), []
    while len(drawn) < most and (not drawn or drawn[-1] != STOP):
        drawn.append(spoken(seen, seed, tokens, len(drawn)))
    vectors = []
    for i, t in enumerate([START, *drawn][: max(0, len(drawn) - 2)]):
        prompt.append(digest(t, i))
        vectors.append(sees(prompt, len(prompt)))
    return drawn, noise(("for the vocoder", speaker), vectors) if vectors else None


def fuse(parts: list):
    need(None not in parts, "a voice is fused before all of its parts are known")
    return ("fused", *parts)


# ---- clients -------------------------------------------------------------------------------------
@dataclasses.dataclass(frozen=True)
class Setting:
    clients: int = 4
    requests: int = 6  # of each client
    sentences: tuple[int, ...] = (1, 1, 1, 2, 3, 8, 20)  # of a request, one of these
    tokens: int = 60  # of a sentence, at most
    recordings: int = 6  # that there are
    leaving: float = 0.35  # how many clients do not wait for the answer
    pausing: float = 0.0  # how many do nothing for so long that the engine gives back memory
    slots: int = 12  # of the engine
    voices: int = 256  # that it remembers
    rules: str = "1.0"
    no_memory: float = 0.0  # how often the GPU has no memory for a step of the analysis of a recording
    no_page_locked: float = 0.0  # how often there is no page-locked memory
    lucky: float | None = None  # how often all guesses of the draft network are right
    closing: bool = False  # whether the engine is closed while requests are open
    failing: str = ""  # "GPU": at some time every call fails; "barrier": the kernel says that its results are wrong
    line: float = 0.05  # see Turns
    look: float = 0.5
    gpu: float | None = None


SETTINGS = {
    "usual": Setting(),
    "many clients": Setting(clients=8),
    "many changes of turns": Setting(clients=6, line=0.3),
    "fast GPU": Setting(clients=12, requests=5, line=0.02, look=0.1, gpu=30),
    "two caches": Setting(clients=6, slots=2),
    "one cache": Setting(slots=1),
    "two voices remembered": Setting(clients=8, voices=2, recordings=5),
    "one voice remembered": Setting(clients=8, voices=1, recordings=3, leaving=0.7),
    "little GPU memory": Setting(clients=8, no_memory=0.1),
    "hardly any GPU memory": Setting(clients=6, no_memory=0.4, recordings=4),
    "long sentences": Setting(requests=3, tokens=900, sentences=(1, 2, 14)),
    "one client, all guesses right": Setting(1, 6, (1, 1, 2), 900, leaving=0.1, lucky=1),
    "two clients, all guesses right": Setting(2, 3, (1, 1, 2), 900, leaving=0.1, lucky=1, line=0.02, look=1, gpu=20),
    "impatient clients": Setting(clients=10, requests=8, recordings=4, leaving=0.95),
    "nobody waits for a long sentence": Setting(clients=3, requests=20, sentences=(1,), tokens=9999, leaving=1),
    "new recordings of several clients": Setting(8, 3, (1,), 900, recordings=2, leaving=0),
    "some of whom leave": Setting(8, 4, (1,), 60, recordings=2, leaving=0.5),
    "patient clients": Setting(clients=10, requests=5, sentences=(1,), leaving=0),
    "early end": Setting(clients=10, closing=True),
    "rules of the master branch": Setting(clients=6, rules="master"),
    "long sentences, master branch": Setting(requests=3, tokens=1000, sentences=(1, 2, 14), rules="master"),
    "new recordings": Setting(clients=6, recordings=40, leaving=0.3),
    "no page-locked memory": Setting(clients=6, no_page_locked=0.5),
    "pauses": Setting(requests=8, recordings=5, no_memory=0.2, no_page_locked=0.3, leaving=0.5, pausing=0.3),
    "GPU fails": Setting(clients=6, failing="GPU"),
    "barrier fails": Setting(clients=6, failing="barrier"),
}


class Simulation:
    def __init__(self, seed: int, how: Setting = SETTINGS["usual"]):
        self.how, Future.numbers = how, itertools.count()
        draw = random.Random(seed)
        turns = self.turns = Turns(seed, how.line, how.look, how.gpu or draw.choice((0.3, 1, 3, 10)))
        self.random, self.stream = turns.random, turns.stream
        self.happened: collections.Counter[str] = collections.Counter()
        self.number = self.left = 0  # of requests; of clients that have finished
        self.fails, self.failed = turns.now + draw.random() * 0.3 if how.failing else math.inf, False
        rules = engine.RULES[how.rules]
        e = self.engine = engine.Engine.__new__(engine.Engine)
        e.rules, e.stream, e.text, e.encoder = rules, turns.stream, lambda text: text, self
        lucky = draw.choice((0.0, 0.7, 1.0)) if how.lucky is None else how.lucky
        e.lm = Decoder(turns.stream, how.slots, -(-rules.positions // 16) * 16, how.tokens, lucky)
        e.rows = Rows(e.lm, engine.TOGETHER * CONDITIONS, rules.most)
        e.vocoder = Vocoder(turns.stream, -(-rules.most // 16) * 16, self._afford)
        self.threads = [Thread(turns, self._client, f"client {i}") for i in range(how.clients)]
        self.threads += [Thread(turns, self._watch, "watch"), Thread(turns, self._close, "close")]

    def run(self) -> collections.Counter[str]:
        """-> how often what has happened"""
        vars(engine).update(self._stand_ins())
        self.engine._start(self.how.slots, self.how.voices)
        self.engine._usual_memory = 0
        self.engine._threads[0].weight = self.random.choice((0.5, 1, 4))
        for thread in self.threads:
            thread.start()
        self.turns.run()
        return self.happened

    def _stand_ins(self) -> dict[str, object]:
        """For what engine.py uses of other modules"""
        turns, space = self.turns, types.SimpleNamespace
        with_turns = lambda c: functools.partial(c, turns)  # noqa: E731
        now, reserved = lambda: turns.now, lambda: self.random.choice((0, 1 << 32))
        page_locked = lambda n, _: Host(turns.stream, self.random.random() < self.how.no_page_locked, n)  # noqa: E731
        log = logging.getLogger("simulation")
        log.disabled = True
        return dict(
            torch=space(
                empty=lambda *_, **__: None,
                int16=None,
                uint8=None,
                cuda=space(
                    Event=Event,
                    OutOfMemoryError=torch.cuda.OutOfMemoryError,
                    set_stream=lambda _: None,
                    stream=contextlib.nullcontext,
                    empty_cache=turns.look,
                    memory_reserved=reserved,
                    host_memory_stats=lambda: {"reserved_bytes.current": reserved()},
                ),
                _C=space(_host_emptyCache=turns.look),
            ),
            cuda=space(**{**vars(cuda), "page_locked": page_locked}),
            time=space(monotonic=now, perf_counter=now, sleep=turns.sleep),
            threading=space(Condition=with_turns(Condition), Lock=with_turns(Lock), Thread=with_turns(Thread)),
            queue=space(SimpleQueue=with_turns(Queue)),
            cf=space(Future=Future, InvalidStateError=cf.InvalidStateError, ThreadPoolExecutor=Readers),
            staged=lambda sound: sound,
            fuse=fuse,
            log=log,
        )

    # ---- voice.VoiceEncoder
    def _afford(self) -> None:
        self.turns.look()
        if self.random.random() < self.how.no_memory:
            raise torch.cuda.OutOfMemoryError("CUDA out of memory")

    def mel(self, samples, rate: int):
        self._afford()
        return ("spectrum", samples, rate)

    def conditioning(self, mel):
        self._afford()
        return ("conditions", mel)

    def speaker(self, mel):
        self._afford()
        need(mel, "a spectrum is missing")
        return ("speaker", mel)

    # ---- threads
    def _read(self, name: str):
        for _ in range(self.random.randint(0, 6)):
            self.turns.give_way()
        return name, 24000

    def _client(self) -> None:
        for _ in range(self.how.requests):
            if self.random.random() < self.how.pausing:
                self.turns.sleep(engine.IDLE_SECONDS + 0.5 + self.random.random())
            elif self.random.random() < 0.3:
                self.turns.sleep(self.random.random() * 0.05)
            self.happened[self._request(self.how.leaving)] += 1
        self.left += 1

    def _request(self, leaving: float) -> str:
        """One request, with all checks -> how it ended"""
        draw, how, turns = self.random, self.how, self.turns
        self.number += 1
        text = [[self.number, k, *range(draw.randint(0, 20))] for k in range(draw.choice(how.sentences))]
        names = [f"voice {draw.randrange(how.recordings)}" for _ in range(draw.choice((1, 1, 1, 2, 3)))]
        recordings = [(name, functools.partial(self._read, name)) for name in names]
        seed, pieces, began = draw.getrandbits(64), [], turns.now
        try:
            request = self.engine.submit(
                text, recordings, seed=seed, heard=pieces.append if (listens := draw.random() < 0.5) else None
            )
        except engine.Unavailable:
            need(how.closing or how.failing, "refused without a reason")
            return "refused"
        if draw.random() < leaving:
            turns.wait(request.future.done, turns.now + draw.choice((0, 0, 0.001, 0.003, 0.01, 0.03)))
            request.future.cancel()
        turns.wait(request.future.done)
        need(turns.now - began < engine.IDLE_SECONDS - 0.5, "nobody was woken up for a request")
        if request.future.cancelled():
            return "cancelled"

        spectra = [("spectrum", name, 24000) for name in names]
        conditions, speakers = ([(what, s) for s in spectra] for what in ("conditions", "speaker"))
        if len(names) > 1:
            conditions, speakers = [fuse(conditions)], [fuse(speakers)]
        rules = self.engine.rules
        want = [expected(rules, ids, conditions[0], speakers[0], seed, how.tokens) for ids in text]
        silent = any(sound is None for _, sound in want)
        if error := request.future.exception():
            for kind, words, reason in (
                (engine.RequestError, "said nothing", silent),
                (engine.Unavailable, "out of GPU memory", how.no_memory),
                (engine.Unavailable, "shutting down", how.closing),
                (engine.Unavailable, "the engine stopped", how.failing),
            ):
                if type(error) is kind and words in str(error) and reason:
                    return words
            raise error
        need(not silent, "sound without tokens")
        tokens, sound = [t for t, _ in want], np.concatenate([s for _, s in want])
        need([t.tolist() for t in request.tokens] == tokens, "wrong tokens")
        pcm = request.future.result()
        need(len(pcm) == len(sound) + 9600 and not pcm[len(sound) :].any(), "a wrong end")
        need(np.array_equal(pcm[: len(sound)], sound), "wrong sound")
        need(not listens or np.array_equal(np.concatenate(pieces), pcm), "wrong pieces")
        return "spoken"

    def _watch(self) -> None:
        """The watchdog of the service must not bark at an engine that works"""
        while self.left < self.how.clients and not self.failed:
            if (trouble := self.engine.trouble(0.05)) and not (self.failed or self.engine._closing):
                raise Wrong(trouble)
            self.turns.sleep(0.002)
            if self.turns.now >= self.fails:
                self._fail()

    def _fail(self) -> None:
        self.failed = True
        if self.how.failing == "GPU":
            self.stream.broken = True
        else:
            self.engine.lm.h_error.real[0] = 1  # from now on, the tokens are wrong

    def _close(self) -> None:
        e, turns = self.engine, self.turns
        if self.how.closing:
            turns.sleep(self.random.random() * 0.3)
        else:
            turns.wait(lambda: self.left == self.how.clients)
        if self.how.failing:
            self._fail()
            need(self._request(leaving=0) != "spoken", "sound after an error")
            need(e.fatal and "the engine stopped" in e.trouble(30), "nobody says that the engine has failed")
        elif not self.how.closing:
            need(turns.wait(lambda: not e._outstanding(), turns.now + 60), "the engine does not come to rest")
            need(sorted(e._free) == list(range(self.how.slots)), "caches are lost")
            need(not e.state.real.any() and not e.drawn.real.any(), "words of the last sentences are left")
            for name, v in e._voices.items():
                need(v.bias and not (v.sound or v.mel or v.parts), "more is kept of a voice than necessary:", name)
            if not (self.how.leaving or self.how.no_memory or self.happened["said nothing"]):
                need(e.counters["recordings"] <= self.how.recordings, "a recording has been analysed again")
        e.close()
        need(not e._open, "a request is left open")
        need(e.fatal or not self.stream.busy, "the GPU still works for an engine that is closed")


if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1].startswith("-"):
        sys.exit(__doc__)
    end, seed = time.time() + float(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 0
    happened, runs = {name: collections.Counter() for name in SETTINGS}, 0
    while time.time() < end:
        for name, how in SETTINGS.items():
            try:
                happened[name] += Simulation(seed, how).run()
            except BaseException:
                print(f"{name}, seed {seed}:")
                raise
            runs += 1
        seed += 1
    for name, counts in happened.items():
        print(f"{name}: {dict(counts)}")
    print(f"{runs} runs, {sum(map(collections.Counter.total, happened.values()))} requests")
