"""Request scheduler.

A request is divided into sentences, as upstream does it.  Each one passes through three stages: tokens of speech
(language model), latent vectors (the same model once more, without guesses) and sound (vocoder).  One thread owns the
GPU and submits everything to a single stream without waiting for it, so the order of submission is the schedule:

  1. sentences whose tokens are complete are finished at once: their requests are closest to completion;
  2. a new recording is analysed, one at a time, as far as the language model needs it;
  3. waiting sentences are admitted while there are free caches;
  4. all running sentences advance by a few passes of the language model.  The next such launch is queued while the one
     before still runs, so that the GPU never waits for Python: early for a sentence that is alone, and late if there
     are others, because whatever 1. to 3. have to do for them would have to wait for it, see Pace.  Nearly nothing of
     that is wasted, because a launch without anything to do ends immediately;
  5. meanwhile, new recordings are analysed for the vocoder, too.

There is only one stream because nothing may run next to a graph, see cuda.Graph.  A second thread waits for the sound
and completes the requests.  Recordings are read and texts processed in the caller's thread.
"""

from __future__ import annotations

import collections
import concurrent.futures as cf
import dataclasses
import logging
import math
import operator
import os
import queue
import threading
import time
from collections.abc import Callable

import numpy as np
import torch

from . import cuda, rounding
from .audio import AT_ONCE, LONGEST, SHORTEST
from .cuda import SMS
from .lm import LAYERS, LM, ROW, START, START_TEXT, STOP_TEXT, Start, V, arrange
from .rows import Rows
from .text import TextFrontEnd
from .vocoder import Vocoder
from .voice import CONDITIONS, VoiceEncoder, fuse

log = logging.getLogger("indextts")
SAMPLE_RATE = 24000
# Sentences in a launch of the decoder.  With another one some SMs have a third job in the attention, which costs a
# quarter more time
TOGETHER = 12
AHEAD = 2  # launches of the decoder that are on the GPU or in its queue, at most
# Taken in advance, for the analysis of a recording and for each voice that is remembered: the driver can need longer to
# provide memory than the GPU for a whole sentence
ANALYSIS_MEMORY, VOICE_MEMORY = 128 << 20, 192 << 10
IDLE_SECONDS, SPARE_MEMORY = 5.0, 128 << 20  # after so much idle time, what has been taken beyond this is given back
STAGED = 16 << 20  # bytes of a recording: 40 s of the usual ones with two channels


@dataclasses.dataclass(frozen=True)
class Pace:
    """How the decoder is launched"""

    passes: int  # of the language model per launch
    left: int  # so many of them may be left when the next one is submitted


# When a sentence arrives or ends, it has to wait for all launches that were submitted before.  Where there is only one,
# it is better if the GPU has enough to do whenever Python is late
ALONE, SHARED = Pace(8, 8), Pace(4, 2)


@dataclasses.dataclass(frozen=True)
class Rules:
    """In what the versions of upstream differ"""

    stop_text: bool  # whether the end of the text is marked while the tokens are drawn
    first: int  # position embedding of the first token
    whole: (
        bool  # whether the repetition penalty hits the tokens 0 ... length of the prompt - 1 from the start, or just 0
    )
    positions: int  # of a prompt and its speech together, at most
    most: int  # tokens of a sentence


RULES = {"1.0": Rules(True, 2, True, 804, 768), "master": Rules(False, 1, False, 1008, 803)}


class RequestError(ValueError):
    """The request itself cannot be served (a client error)."""


class Unavailable(RuntimeError):
    """The engine cannot serve the request now; another attempt may succeed."""


def staged(sound: tuple[np.ndarray, int]) -> tuple[torch.Tensor, int]:
    """The samples of a recording in memory from which the GPU copies by itself, unless there are too many"""
    x, rate = sound
    if not SHORTEST * rate <= x.shape[-1] * SAMPLE_RATE <= LONGEST * rate:
        raise RequestError(f"a recording of {x.shape[-1] / rate:.3f} s is too short or too long")
    samples = cuda.page_locked(x.shape, torch.float32) if x.nbytes <= STAGED else torch.empty(x.shape)
    np.copyto(samples.numpy(), x)
    return samples, rate


def settle(future: cf.Future, outcome) -> None:
    """Without effect if the future was cancelled or settled in the meantime."""
    try:
        (future.set_exception if isinstance(outcome, BaseException) else future.set_result)(outcome)
    except cf.InvalidStateError:
        pass


def finish(pcm: np.ndarray, silence: float = 0.4, threshold: int = 1000) -> np.ndarray:
    """Upstream's trim_and_pad_silence: at least `silence` seconds behind the last sample that is loud enough"""
    quiet = len(pcm)
    for end in range(len(pcm), 0, -SAMPLE_RATE):  # mostly within the last second
        loud = np.flatnonzero(np.abs(pcm[max(0, end - SAMPLE_RATE) : end].astype(np.int32)) >= threshold)
        if len(loud):
            quiet = len(pcm) - (max(0, end - SAMPLE_RATE) + int(loud[-1]) + 1)
            break
    else:
        quiet = 0
    missing = int(silence * SAMPLE_RATE) - quiet
    return np.concatenate([pcm, np.zeros(missing, np.int16)]) if missing > 0 else pcm


class Request:
    """Sound of all sentences, delivered in any order"""

    def __init__(self, sentences: int, heard: Callable[[np.ndarray], object] | None = None):
        self.parts: list[np.ndarray | None] = [None] * sentences
        self.tokens: list[np.ndarray | None] = [None] * sentences
        self.future: cf.Future[np.ndarray] = cf.Future()
        self.times: dict[str, float] = {}
        self._heard, self._next = heard, 0  # sentences that have been handed over to `heard`

    def stamp(self, name: str) -> None:
        self.times[name] = time.perf_counter()

    def deliver(self, index: int, pcm: np.ndarray) -> None:  # only called by the finisher thread
        self.parts[index] = pcm
        if self.future.done():
            return
        try:
            while self._heard and self._next < len(self.parts) and (part := self.parts[self._next]) is not None:
                self._heard(part)
                self._next += 1
            if any(p is None for p in self.parts):
                return
            pcm = np.concatenate(self.parts)
            samples, pcm = len(pcm), finish(pcm)
            if self._heard and len(pcm) > samples:
                self._heard(pcm[samples:])
        except Exception as exc:  # of the caller's function
            settle(self.future, exc)
        else:
            settle(self.future, pcm)


class Voice:
    """What the engine knows of a recording, or of several that are fused.  Until the GPU thread has analysed it, only
    where that comes from"""

    def __init__(self, sound: tuple[torch.Tensor, int] | None = None, parts: tuple[Voice, ...] = ()):
        self.sound, self.parts = sound, parts
        self.mel: torch.Tensor | None = None  # of the sound, until everything is known
        self.conditions: torch.Tensor | None = None  # [CONDITIONS, D] in front of the text
        self.speaker: torch.Tensor | None = None
        self.bias: torch.Tensor | None = None  # `speaker` as the vocoder needs it


def calibrated(gpt: dict[str, torch.Tensor], small: dict[str, dict]) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    """The codes and scales of all matrices of the language model as [outputs, inputs] (rounding.py)"""
    exact = lambda n: gpt[n].to("cuda", torch.float32)  # noqa: E731
    return {
        n: rounding.restore(exact(n) if n == "mel_head.weight" else exact(n).T.contiguous(), small[n])
        for n in rounding.names(LAYERS)
    }


class _Sentence:
    def __init__(self, request: Request, index: int, ids: list[int], voice: Voice, seed: int):
        self.request, self.index, self.ids, self.voice, self.seed = request, index, ids, voice, seed
        self.slot = self.length = self.drawn = 0  # its cache; positions of its prompt; tokens drawn so far
        self.tokens: np.ndarray | None = None


def positions(slot: int, first: int, tokens: list[int], places: list[int]) -> np.ndarray:
    """What the language model shall compute at the positions first, first + 1, ... of a cache (see Rows.run), rounded
    up to whole tiles.  places: of the position embeddings"""
    n = len(tokens)
    r = np.zeros(-(-n // 8) * 8, ROW)
    r["slot"], r["slot"][:n] = -1, slot
    r["tok"][:n], r["pos"][:n] = tokens, places
    r["at"][:n] = np.arange(first, first + n)
    r["limit"][:n] = r["at"][:n] + 1
    return r


def layout(n: int) -> tuple[int, int, int]:
    """For n sentences at once: rows of each, columns of the draft network for each, depth of the guesses"""
    for most, rows, columns in ((1, 16, 8), (2, 8, 4), (4, 4, 2), (8, 2, 1)):
        if n <= most:
            return rows, columns, 8
    return 1, 1, 8


class Engine:
    def __init__(
        self,
        model_dir: str,
        assets_dir: str,
        *,
        rules: str = "1.0",
        slots: int = TOGETHER,
        voices: int = 256,
        cache_dir: str | None = None,
        warm_up: bool = True,
    ):
        """model_dir: the published checkpoint.  assets_dir: the draft network and the calibrated 8-bit weights.  rules:
        the version of upstream whose results are reproduced.  slots: sentences that are decoded at the same time, each
        of them takes about 160 MB.  voices: how many are remembered"""
        t = time.perf_counter()
        if (units := torch.cuda.get_device_properties(0).multi_processor_count) < SMS:
            # Each SM has a share of every matrix, and they wait for each other: with fewer they would do so forever
            raise RuntimeError(f"the engine needs a GPU with {SMS} SMs, like the RTX 4090; this one has {units}")

        def load(directory, name):
            return torch.load(os.path.join(directory, name), map_location="cpu", mmap=True, weights_only=True)

        self.rules = RULES[rules]
        gpt, vocoder = load(model_dir, "gpt.pth"), load(model_dir, "bigvgan_generator.pth")
        gpt, vocoder = gpt.get("model", gpt), vocoder.get("generator", vocoder)
        self.stream = torch.cuda.Stream()
        with cf.ThreadPoolExecutor(1) as aside, torch.inference_mode():
            grammars = cache_dir or cuda.cache_dir() / "grammars"
            text = aside.submit(TextFrontEnd, os.path.join(model_dir, "bpe.model"), grammars)
            self.encoder = VoiceEncoder(gpt, vocoder)
            weights = arrange(gpt, calibrated(gpt, load(assets_dir, "rounding.pt")))
            room = -(-self.rules.positions // 16) * 16
            self.lm = LM(weights, load(assets_dir, "draft.pt"), slots=slots, positions=room)
            del weights
            cache, room = (self.lm.buf["kv"], self.lm.buf["ks"]), TOGETHER * CONDITIONS
            self.rows = Rows(gpt, *cache, slots, self.lm.PT, vectors=room, latents=self.rules.most)
            torch.cuda.empty_cache()  # for the graphs of the vocoder, whose memory PyTorch does not manage
            self.vocoder = Vocoder(vocoder, self.stream, tokens=-(-self.rules.most // 16) * 16)
            if warm_up:
                self.vocoder.warm_up()
            self.text = text.result()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        self._start(slots, voices)
        if warm_up:
            self._warm_up()
        self._reserve()  # now that everything has been used once: the libraries keep some of what they take then
        log.info("ready after %.1f s, %.1f GB of GPU memory", time.perf_counter() - t, self._usual_memory / 2**30)

    def _start(self, slots: int, voices: int) -> None:
        """The books of the scheduler, and its threads"""
        self.state, self.drawn = self.lm.h_state.numpy(), self.lm.h_out.numpy()
        self.errors = self.lm.h_error.numpy(), self.rows.h_error.numpy()
        self.fatal: BaseException | None = None
        self.progress = time.monotonic()
        self.counters: collections.Counter[str] = collections.Counter()
        self._wake = threading.Condition()
        self._incoming: list[_Sentence] = []
        self._free = list(range(slots))
        self._joining: list[_Sentence] = []  # admitted since the last launch
        self._places: list[_Sentence | None] = []  # of the last launch; None if the sentence has ended
        self._before = 0  # rows of each place in the last launch
        # Launches that are not complete, as far as is known: their ends, and how many passes they have
        self._flying: collections.deque[tuple[torch.cuda.Event, int]] = collections.deque()
        self._passed = 0  # passes of the first one that have been noticed
        self._shared = False  # there are several requests at a time: the last one came while another was open
        self._spoken: list[_Sentence] = []
        # Caches of abandoned sentences, and when they are free
        self._limbo: collections.deque[tuple[torch.cuda.Event, int]] = collections.deque()
        self._rendering: collections.deque[float] = collections.deque()  # since when each sound has been in work
        self._finishing: queue.SimpleQueue = queue.SimpleQueue()
        self._open: set[cf.Future] = set()
        self._closing, self._resting = False, True
        self._voices: collections.OrderedDict[object, Voice] = collections.OrderedDict()
        self._voices_lock, self._voices_max = threading.Lock(), voices
        self._usual_memory = math.inf  # until the start is complete
        self._threads = [
            threading.Thread(target=f, name=f"indextts-{n}", daemon=True)
            for n, f in (("gpu", self._gpu_loop), ("finish", self._finish_loop))
        ]
        for thread in self._threads:
            thread.start()

    def _warm_up(self) -> None:
        """The first use of every part takes longer.  What is said here, and by which voice, does not matter"""
        noise = np.random.default_rng(0).normal(0, 0.05, (2, 3 * SAMPLE_RATE)).astype(np.float32)
        for text, voices in (("你好。", 1), ("Hello. " * 60, 2)):
            self.synthesize(text, [(f"warm-up {i}", lambda: (noise, SAMPLE_RATE)) for i in range(voices)], seed=8)
        self._voices.clear()
        self.counters.clear()

    def _reserve(self) -> None:
        """Gives back the memory that is not in use, except for what usual requests need"""
        torch.cuda.empty_cache()
        sizes = [ANALYSIS_MEMORY] + [VOICE_MEMORY] * (self._voices_max + 64)
        with torch.cuda.stream(self.stream):  # it is only used again on the stream for which it was taken
            try:
                blocks = [torch.empty(n, dtype=torch.uint8, device="cuda") for n in sizes]
            except torch.cuda.OutOfMemoryError:
                log.warning("other processes have taken the memory that this one would like to keep")
            else:
                del blocks
        self._usual_memory = torch.cuda.memory_reserved()

    # ---- interface -------------------------------------------------------------------------------
    def synthesize(self, text: str, recordings: list, *, seed: int | None = None, timeout: float = 180.0) -> np.ndarray:
        """24 kHz mono int16 samples; see `submit`"""
        request = self.submit(text, recordings, seed=seed)
        try:
            return request.future.result(timeout)
        except cf.TimeoutError:
            raise Unavailable(f"synthesis took longer than {timeout:g} s") from None
        finally:
            request.future.cancel()  # no effect once it is done

    def submit(
        self,
        text: str,
        recordings: list,
        *,
        seed: int | None = None,
        heard: Callable[[np.ndarray], object] | None = None,
    ) -> Request:
        """recordings: [(key, read)], several to fuse the voices.  read() returns (fp32 samples [channels, n], sample
        rate) and is called only if the engine does not know the key, whatever that is.  `request.future` yields the
        samples; cancelling it frees all resources of the request.  heard: gets the samples piece by piece, in order, as
        soon as they are known; it is called by a thread of the engine, which it must not keep waiting."""
        sentences = self.text(text)
        if not sentences:
            raise RequestError("the text contains nothing that can be spoken")
        if seed is None or seed == -1:  # both mean the same to vLLM
            seed = int.from_bytes(os.urandom(8), "little")
        seed = operator.index(seed) & 0xFFFFFFFFFFFFFFFF
        voice = self._voice(recordings)  # from here on nothing may fail: the recordings would wait in vain
        request = Request(len(sentences), heard)
        request.stamp("submit")
        with self._wake:
            if self._closing:
                raise Unavailable("the engine is not running")
            if not self._outstanding():
                self.progress = time.monotonic()  # the clock of `trouble` starts
            self._shared = bool(self._open)
            self._open.add(request.future)
            self._incoming += [_Sentence(request, i, ids, voice, seed) for i, ids in enumerate(sentences)]
            self.counters["requests"] += 1
            self._wake.notify()
        # The callback must not refer to the request: it would become a reference cycle, and its sound would wait for
        # the garbage collector.
        request.future.add_done_callback(self._open.discard)
        return request

    def _voice(self, recordings: list) -> Voice:
        if not recordings:
            raise RequestError("a recording of the voice is missing")
        keys = [k for k, _ in recordings]
        fused = keys[0] if len(keys) == 1 else ("fused", *keys)
        have = self._remembered([fused])
        if fused not in have:
            have = self._remembered(dict.fromkeys(keys))
            new = {k: read for k, read in dict(recordings).items() if k not in have}
            if new:  # threads of its own: a recording can take seconds, and no other request shall wait for it
                with cf.ThreadPoolExecutor(min(AT_ONCE, len(new)), "indextts-read") as readers:
                    sounds = list(readers.map(lambda read: staged(read()), new.values()))
                have |= self._remember({k: Voice(sound) for k, sound in zip(new, sounds)})
            if len(keys) > 1:
                own = Voice(parts=tuple(have[k] for k in keys))
                have |= self._remember({fused: own})
                if (first := have[fused]) is not own:  # perhaps nobody will analyse the parts that only this one has
                    own.parts = tuple(v for v in own.parts if v not in first.parts)
                    self._forget(own)
        return have[fused]

    def _remembered(self, keys) -> dict[object, Voice]:
        with self._voices_lock:
            have = {k: self._voices[k] for k in keys if k in self._voices}
            for k in have:
                self._voices.move_to_end(k)
        return have

    def _remember(self, voices: dict[object, Voice]) -> dict[object, Voice]:
        """Another request may have been faster, then its object counts"""
        with self._voices_lock:
            have = {k: self._voices.setdefault(k, v) for k, v in voices.items()}
            while len(self._voices) > self._voices_max:
                self._voices.popitem(last=False)
        return have

    def _forget(self, voice: Voice) -> None:
        """Called when nobody waits for this voice any longer.  If it is not known completely, it is not remembered
        either: the samples of a recording can take hundreds of megabytes"""
        with self._voices_lock:
            for k in [k for k, v in self._voices.items() if v.bias is None and (v is voice or v in voice.parts)]:
                del self._voices[k]

    def trouble(self, patience: float) -> str | None:
        """Why the engine has to be restarted, if it has to: it failed, or has something to do but completed nothing for
        `patience` seconds, or one sound has taken so long, whatever else goes on"""
        if self.fatal:
            return f"the engine stopped: {self.fatal}"
        busy = self._outstanding()  # before the look at the clock, which starts when work arrives
        idle = time.monotonic() - min([self.progress, *self._rendering])
        return f"the engine made no progress for {idle:.0f} s" if busy and idle > patience else None

    def _outstanding(self) -> bool:
        """Whether the GPU has to complete something.  That can be for requests that nobody waits for any longer, and
        what the GPU thread is submitting at the moment is in none of the queues."""
        return bool(self._open or self._has_work() or self._rendering or not self._resting)

    def _has_work(self) -> bool:
        """Whether there is something to do for the GPU thread or to be awaited by it"""
        return bool(self._incoming or self._joining or any(self._places) or self._spoken or self._limbo)

    def close(self) -> None:
        self._stop(Unavailable("the engine is shutting down"))
        for t in self._threads:
            t.join()
        if not self.fatal:
            self.stream.synchronize()  # launches for abandoned sentences still write to the memory of the engine

    # ---- GPU thread ------------------------------------------------------------------------------
    @torch.inference_mode()
    def _gpu_loop(self) -> None:
        try:
            torch.cuda.set_stream(self.stream)
            while self._wait_for_work():
                self._collect()
                busy = self._render()
                busy |= self._analyse()
                busy |= self._admit()
                busy |= self._advance()
                busy |= self._characterise()
                cuda.flush(self.stream)
                if not busy:
                    time.sleep(5e-5)
        except BaseException as exc:
            self._fail(exc)
        self._finishing.put(None)

    def _wait_for_work(self) -> bool:
        """False when the engine closes"""
        while True:
            with self._wake:
                self._resting = True
                if self._wake.wait_for(lambda: self._has_work() or self._closing, IDLE_SECONDS):
                    self._resting = self._closing
                    return not self._closing
            # Long recordings make the allocators grow by up to 1 GB, and there are other processes
            if not self._open and torch.cuda.memory_reserved() > self._usual_memory + SPARE_MEMORY:
                self._reserve()
            if not self._open and torch.cuda.host_memory_stats()["reserved_bytes.current"] > SPARE_MEMORY:
                torch._C._host_emptyCache()  # torch.cuda.empty_cache for page-locked memory

    def _collect(self) -> None:
        """Takes finished and abandoned sentences out of the batch.  First it finds out which launches are complete:
        what is still unknown of the sentences afterwards can only be the work of those that are left in `_flying`"""
        while self._flying and self._flying[0][0].query():
            self._flying.popleft()
            self._passed = 0
        more = False
        for place, s in enumerate(self._places):
            if s is None:
                continue
            word = int(self.state[s.slot])
            more |= s.drawn != word & 0xFFFFFF  # every pass gives at least one token
            s.drawn = word & 0xFFFFFF
            if word >> 24:
                tokens = self.drawn[s.slot, : s.drawn]
                while not tokens.all():  # they may arrive a little later than the state
                    pass
                s.tokens = tokens - 1
                tokens[:] = self.state[s.slot] = 0
                self._places[place] = None
                self._spoken.append(s)
                self.counters["tokens"] += s.drawn
            elif s.request.future.done():  # launches that were already submitted still write to its cache
                self._places[place] = None
                self._limbo.append((self.stream.record_event(), s.slot))
                self._forget(s.voice)
        if more:
            self._passed += 1
            self.progress = time.monotonic()
        while self._limbo and self._limbo[0][0].query():
            slot = self._limbo.popleft()[1]
            self.drawn[slot] = self.state[slot] = 0
            self._free.append(slot)

    def _render(self) -> bool:
        """Tokens -> sound, for as many sentences as there is room for"""
        batch, rows, wanted, to, first = [], [], [], 0, 0
        while self._spoken and to + len(self._spoken[0].tokens) - 2 <= self.rules.most:
            s = self._spoken[0]
            s.request.stamp("spoken")
            n = len(s.tokens) - 2  # upstream drops the last two, one of which is the end
            if n <= 0:  # upstream fails, too
                settle(s.request.future, RequestError("the model said nothing for a sentence"))
            for v in (*s.voice.parts, s.voice):  # mostly known by now
                if v.bias is None and not s.request.future.done():
                    self._characterise(v)
            del self._spoken[0]  # not before: `_afford` has to find the requests that want this voice
            if s.request.future.done():
                self._free.append(s.slot)
                self._forget(s.voice)
                continue
            # The latent vector of a token is what the model makes of the one before it or of the marked end of the text
            head = [] if self.rules.stop_text else [V + STOP_TEXT]
            r = positions(
                s.slot, s.length - 1, [*head, START, *s.tokens[: n - 1]], [len(s.ids) + 1] * len(head) + list(range(n))
            )
            wanted.append((first + len(head), n, to))
            batch.append((s, slice(to, to + n)))
            rows.append(r)
            to, first = to + n, first + len(r)
        if not batch:
            return False
        self._compute(rows, wanted)
        for s, part in batch:
            self._free.append(s.slot)
            n = self.vocoder([self.rows.buf["latent"][part]], [s.voice.bias])[-1]
            host = cuda.page_locked(n, torch.int16).copy_(self.vocoder.pcm[:n], non_blocking=True)
            done = torch.cuda.Event(blocking=True)
            done.record(self.stream)
            self._rendering.append(time.monotonic())
            self._finishing.put((done, host, s))
        return True

    def _compute(self, rows: list[np.ndarray], wanted=()) -> None:
        """rows: of several sentences, each in whole tiles: prompts for the decoder, or, if latent vectors are `wanted`,
        what it has drawn: [(first row, number, place)]"""
        rows, most = np.concatenate(rows), self.rows.tiles * 8
        for a in range(0, len(rows), most):
            self.rows.run(self.stream, rows[a : a + most], int(rows["limit"].max()), decoder=not wanted)
            for first, n, to in wanted:
                low, high = max(first, a), min(first + n, a + most)
                if low < high:
                    self.rows.latents(self.stream, low - a, high - low, to + low - first)

    def _analyse(self) -> bool:
        """What the language model has to know of a voice.  One recording at a time, so that the running sentences get
        their turn in between"""
        with self._wake:
            voice = next(
                (v for s in self._incoming[:TOGETHER] for v in (*s.voice.parts, s.voice) if v.conditions is None), None
            )
        if voice is None:
            return False

        def analyse() -> None:
            if voice.parts:
                voice.conditions = fuse([v.conditions for v in voice.parts])
            else:
                voice.mel = self.encoder.mel(*voice.sound)
                voice.conditions, voice.sound = self.encoder.conditioning(voice.mel), None
                self.counters["recordings"] += 1

        self._afford(voice, analyse)
        return True

    def _characterise(self, voice: Voice | None = None) -> bool:
        """What the vocoder has to know of a voice.  That can wait until its sentences are being decoded, so that the
        first token does not have to"""
        if voice is None:
            here = (s.voice for s in (*self._joining, *self._places) if s is not None and s.voice.bias is None)
            voice = next((v for w in here for v in (*w.parts, w) if v.bias is None), None)
        if voice is None:
            return False

        def characterise() -> None:
            voice.speaker = fuse([v.speaker for v in voice.parts]) if voice.parts else self.encoder.speaker(voice.mel)
            voice.bias = self.vocoder.voice(voice.speaker)
            voice.mel, voice.parts = None, ()  # a fusion does not keep the voices it was made of

        self._afford(voice, characterise)
        return True

    def _afford(self, voice: Voice, compute: Callable[[], None]) -> None:
        """If another process has taken the memory that this voice needs, the requests that want it fail, but the engine
        lives.  (Not a context manager: it would hold the traceback, and with it the tensors, until it has ended.)"""
        try:
            compute()
        except RuntimeError as exc:
            if not cuda.out_of_memory(exc):
                raise
            log.error("out of GPU memory for a recording")
            reason = f"out of GPU memory: {exc.with_traceback(None)}"  # the traceback keeps tensors in memory
            torch.cuda.empty_cache()
            with self._wake:
                everywhere = (*self._incoming, *self._joining, *self._places, *self._spoken)
                failed = {s.request for s in everywhere if s and (voice is s.voice or voice in s.voice.parts)}
            for request in failed:
                settle(request.future, Unavailable(reason))

    def _admit(self) -> bool:
        """Fills caches with the prompts of waiting sentences."""
        joined, waiting, rows, vectors = [], [], [], {}
        room = TOGETHER - len(self._joining) - sum(s is not None for s in self._places)
        with self._wake:
            for i, s in enumerate(self._incoming):
                if s.request.future.done():
                    self._forget(s.voice)
                    continue
                # with START, the first token that the decoder gets
                s.length = CONDITIONS + 1 + len(s.ids) + self.rules.stop_text + 1
                if not self._free or len(joined) == room or sum(map(len, rows)) + s.length + 6 > self.rows.tiles * 8:
                    waiting += self._incoming[i:]
                    break
                if s.voice.conditions is None:
                    waiting.append(s)
                    continue
                s.slot = self._free.pop()
                k = vectors.setdefault(s.voice, len(vectors)) * CONDITIONS
                text = [START_TEXT, *s.ids, STOP_TEXT][: s.length - 1 - CONDITIONS]
                rows.append(
                    positions(
                        s.slot,
                        0,
                        [-1 - k - j for j in range(CONDITIONS)] + [V + t for t in text],
                        [0] * CONDITIONS + list(range(len(text))),
                    )
                )
                joined.append(s)
            self._incoming = waiting
        if not joined:
            return False
        for voice, k in vectors.items():
            self.rows.buf["upload"][k * CONDITIONS : (k + 1) * CONDITIONS] = voice.conditions
        self._compute(rows)
        for s in joined:
            s.request.times.setdefault("admit", time.perf_counter())
        self._joining += joined
        return True

    def _advance(self) -> bool:
        """The next launch of the decoder, with the sentences that go on and those that have joined.  It relies on
        what `_collect` has found.  More launches can be complete by now, but this must not count: what they have done
        to the sentences is not known yet"""
        old = [i for i, s in enumerate(self._places) if s is not None]
        places, rules = [self._places[i] for i in old] + self._joining, self.rules
        pace = SHARED if len(places) > 1 or self._shared else ALONE
        submitted = sum(passes for _, passes in self._flying)
        if not places or len(self._flying) == AHEAD or submitted - self._passed > pace.left:
            return False
        new = [
            Start(
                s.slot,
                s.length - 1,
                min(rules.positions - s.length, rules.most),
                rules.first,
                s.length if rules.whole else 1,
                (s.seed & 0xFFFFFFFF, s.seed >> 32),
            )
            for s in self._joining
        ]
        rows, columns, depth = layout(len(places))
        # What a sentence can have reached when this launch ends: a pass yields 9 tokens at most
        reach = max(s.length + s.drawn for s in places) + (submitted + pace.passes) * 9 + 16
        self.lm.launch(
            self.stream,
            len(places) * rows,
            passes=pace.passes,
            S=len(places),
            C_=columns,
            depth=depth,
            positions=min(reach, (self.lm.PT - 2) * 16),
            before=self._before,
            places=old + new,
        )
        self._places, self._joining, self._before = places, [], rows
        self._flying.append((self.stream.record_event(), pace.passes))
        self.counters["launches"] += 1
        self.counters["launched_sentences"] += len(places)
        return True

    # ---- completion ------------------------------------------------------------------------------
    def _finish_loop(self) -> None:
        try:
            for done, host, s in iter(self._finishing.get, None):
                done.synchronize()
                if any(e[0] for e in self.errors):
                    raise cuda.CudaError("a barrier inside a kernel was not reached in time")
                self.progress = time.monotonic()
                self._rendering.popleft()
                self.counters["sentences"] += 1
                self.counters["samples"] += len(host)
                s.request.tokens[s.index] = s.tokens
                s.request.stamp("done")
                s.request.deliver(s.index, host.numpy())
                del host, s
        except BaseException as exc:
            self._fail(exc)

    def _fail(self, exc: BaseException) -> None:
        """A CUDA error is final for the whole process; whoever runs the engine has to restart it."""
        log.critical("the engine stopped", exc_info=exc)
        self.fatal = self.fatal or exc
        self._stop(Unavailable(f"the engine stopped: {exc}"))

    def _stop(self, reason: Unavailable) -> None:
        with self._wake:
            self._closing = True
            self._wake.notify()
            abandoned = list(self._open)
        for future in abandoned:
            settle(future, reason)
