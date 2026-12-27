"""Request scheduler.

A request is split into text segments.  Each passes through three stages: speech tokens (language model, one batch row
per segment), mel spectrogram (flow decoder, packed batch) and waveform (vocoder, padded batch).  One thread owns the
GPU and submits everything to a single stream without waiting for it, so the order of submission is the schedule:

  1. segments whose tokens are complete are rendered at once: their requests are closest to completion;
  2. a new voice is analysed;
  3. waiting segments are admitted while there are free cache slots, a limited number of prompt tokens at a time;
  4. all running segments advance by a few passes of the language model.  The next such chunk is queued while the
     previous one still runs, so the GPU does not idle while Python thinks, and no more than that is wasted when a
     segment ends.

There is only one stream because nothing may run next to a graph, see cuda.Graph.  A second thread waits for finished
audio and completes the requests.  Recordings are decoded and texts processed in the caller's thread, with the help of
programs of their own (decode.py, normalize.py).  The language model is bitwise independent of the batch, so a request
with a fixed seed always gets the same tokens.

About one segment in a hundred fails in the model itself, in upstream as well: it is mute, or the model finds no end,
and then the text is mostly incomplete or followed by noise.  Such segments are made again with other random numbers
(`attempts`).  All others are what a single attempt yields.
"""

from __future__ import annotations

import collections
import concurrent.futures as cf
import contextlib
import gc
import hashlib
import logging
import math
import os
import queue
import threading
import time

import numpy as np
import torch
import torch.nn.functional as F

from . import cuda, encode
from .flow import FlowDecoder
from .lm import DONE_LENGTH, ROW, TASK, SpeechLM
from .noise import reference_noise
from .prompt import Prompt, PromptEncoder, decode_audio, levels
from .text import END_OF_PROMPT, HARD_LIMIT, TextFrontend
from .vocoder import Vocoder

log = logging.getLogger("cv3")
SAMPLE_RATE = 24000
SYSTEM = "You are a helpful assistant."
MODES = ("zero_shot", "instruct", "cross_lingual")
MIN_RATIO, MAX_RATIO = 2, 20  # bounds of the speech length in tokens per text token
SILENT, MAX_SILENT = frozenset((1, 2, 28, 29, 55, 248, 494, 2241, 2242, 2322, 2323)), 5
IDLE_SECONDS, SPARE_MEMORY = 5.0, 256 << 20  # after so much idle time, memory beyond this is given back
MUTE_DROP, MUTE_RANGE, FAINTEST = 6.0, 4.0, -90.0  # dB, see is_mute


class RequestError(ValueError):
    """The request itself cannot be served (a client error)."""


class Unavailable(RuntimeError):
    """The engine cannot serve the request now; another attempt may succeed."""


def settle(future: cf.Future, outcome) -> None:
    """Without effect if the future was cancelled or settled in the meantime."""
    try:
        (future.set_exception if isinstance(outcome, BaseException) else future.set_result)(outcome)
    except cf.InvalidStateError:
        pass


class Request:
    """Audio of all segments, delivered in any order."""

    prompt: Prompt
    parts: list[np.ndarray | None]

    def __init__(self, speed: float):
        self.speed, self.future = speed, cf.Future()
        self.times: dict[str, float] = {}

    def stamp(self, name: str) -> None:
        self.times[name] = time.perf_counter()

    def deliver(self, index: int, pcm: np.ndarray) -> None:  # only called by the finisher thread
        self.parts[index] = pcm
        if all(p is not None for p in self.parts):
            self.stamp("done")
            settle(self.future, np.concatenate(self.parts))


class _Segment:
    def __init__(
        self,
        request: Request,
        index: int,
        embedding: np.ndarray,
        last_token: int,
        min_len: int,
        max_len: int,
        seed: int,
        attempts: int,
    ):
        self.request, self.index, self.embedding, self.last_token = request, index, embedding, last_token
        self.min_len, self.max_len, self.seed, self.attempts = min_len, max_len, seed, attempts  # attempts left
        self.slot = 0
        self.tokens: np.ndarray | None = None

    @property
    def frames(self) -> int:
        return 2 * (len(self.request.prompt) + len(self.tokens))


def length_bounds(mode: str, head: list[int], spoken: list[int]) -> tuple[int, int]:
    """Fewest and most speech tokens for a segment.  In upstream, what precedes a cross-lingual text is a part of it."""
    count = len(spoken) + (len(head) if mode == "cross_lingual" else 0)
    return MIN_RATIO * count, MAX_RATIO * count


def drop_long_silences(tokens: np.ndarray) -> np.ndarray:
    """Upstream's filter: of a run of silent tokens only the first five are rendered."""
    keep, run = np.ones(len(tokens), bool), 0
    for i, t in enumerate(tokens.tolist()):
        run = run + 1 if t in SILENT else 0
        keep[i] = run <= MAX_SILENT
    return tokens[keep]


def is_mute(pcm: np.ndarray, voice: Prompt) -> bool:
    """Whether a clip contains no speech, only noise: it is quieter than the recording of the voice, and its level
    varies too little for speech.  The quieter a clip is, the more it may vary and still count as mute.  The measurement
    behind the limits is in docs/results/mute.txt.  In 16 bits, nothing is left of what is quieter than the faintest
    level."""
    quiet, loud = levels(pcm.astype(np.float32) / 32768, SAMPLE_RATE)
    drop = voice.loudness - loud
    return drop > MUTE_DROP and loud - max(quiet, FAINTEST) < MUTE_RANGE + drop


class Engine:
    def __init__(
        self,
        model_dir: str,
        assets_dir: str,
        *,
        slots: int = 32,
        chunk: int | None = None,
        prefill_budget: int = 512,
        render_budget: int = 4096,
        voices: int = 256,
        attempts: int = 3,
        warm_up: bool = True,
    ):
        """model_dir: the published model; assets_dir: `grammars` for text normalisation, the draft network `draft.pt`
        and `rounding.pt` for the weights of the language model; slots: segments generated at the same time; chunk:
        language model passes per submission (None: measured at start-up); prefill_budget: prompt tokens admitted
        between two chunks; render_budget: packed flow tokens per batch; voices: size of the voice prompt cache;
        attempts: for a segment that fails (1: whatever the model yields, like upstream)."""
        torch.set_num_threads(1)  # the CPU only assembles small arrays

        def load(name, where=model_dir):
            return torch.load(f"{where}/{name}.pt", map_location="cpu", weights_only=True, mmap=True)

        def optional(name, without):
            if os.path.exists(f"{assets_dir}/{name}.pt"):
                return load(name, assets_dir)
            log.warning("no %s.pt in %s: %s", name, assets_dir, without)

        draft = optional("draft", "speech tokens are made one at a time, which takes twice as long")
        rounding = optional("rounding", "the language model is less exact and fails slightly more often")
        flow_noise, excitation = reference_noise()
        self.stream = torch.cuda.Stream()
        self.text = TextFrontend(f"{model_dir}/CosyVoice-BlankEN", f"{assets_dir}/grammars")
        self.encoder = PromptEncoder(model_dir, stream=self.stream)
        self.lm = SpeechLM(load("llm"), draft, rounding, slots=slots, stream=self.stream)
        self.flow = FlowDecoder(load("flow"), flow_noise, stream=self.stream)
        self.vocoder = Vocoder(load("hift"), excitation, stream=self.stream)
        self.chunk, self.prefill_budget, self.render_budget = chunk or 2, prefill_budget, render_budget
        self.attempts = attempts
        self._voices: collections.OrderedDict[bytes, Prompt] = collections.OrderedDict()
        self._voices_max, self._voices_lock = voices, threading.Lock()
        self._wake = threading.Condition()
        self._incoming: collections.deque[_Segment] = collections.deque()  # guarded by _wake, like the next two
        self._recordings: collections.deque[tuple[cf.Future, np.ndarray, int]] = collections.deque()  # new voices
        self._open: set[cf.Future] = set()  # what somebody waits for
        self._voice: tuple[cf.Future, Prompt] | None = None  # being analysed; from here on for the GPU thread only
        self._resting = True  # whether that thread waits for work
        self._running: dict[int, _Segment] = {}  # row -> segment
        self._spoken: collections.deque[_Segment] = collections.deque()  # tokens complete, audio not yet submitted
        self._free = list(range(slots))
        self._limbo: collections.deque[tuple[torch.cuda.Event, list[int]]] = collections.deque()
        self._finishing: queue.SimpleQueue = queue.SimpleQueue()
        self._rendering: collections.deque[torch.cuda.Event] = collections.deque()  # one per entry of that queue
        self._delivering = math.inf  # since when the finisher thread is busy with one of them
        self._spent: collections.deque[torch.Tensor] = collections.deque()  # buffers to be freed by the GPU thread
        self._closing = False
        self.fatal: BaseException | None = None
        self.progress, self._passed = time.monotonic(), 0  # when the GPU was last seen to complete something; passes
        self.counters = collections.Counter()
        if warm_up:
            self._warm_up(calibrate=chunk is None)
        self._usual_memory = torch.cuda.memory_reserved()
        self._threads = [
            threading.Thread(target=f, name=n, daemon=True)
            for f, n in ((self._gpu_loop, "cv3-gpu"), (self._finish_loop, "cv3-finish"))
        ]
        for t in self._threads:
            t.start()
        if warm_up:
            self._try_out()
        gc.collect()
        gc.freeze()  # keeps garbage collection pauses short

    # ---- interface (any thread) ------------------------------------------------------------------
    def synthesize(
        self,
        text: str,
        audio: bytes,
        *,
        mode: str = "zero_shot",
        prompt_text: str = "",
        speed: float = 1.0,
        seed: int | None = None,
        timeout: float = 180.0,
    ) -> np.ndarray:
        """Returns 24 kHz mono int16 samples."""
        end = time.monotonic() + timeout
        try:
            request = self.submit(
                text, audio, mode=mode, prompt_text=prompt_text, speed=speed, seed=seed, timeout=timeout
            )
            try:
                return request.future.result(end - time.monotonic())
            finally:
                request.future.cancel()  # no effect once it is done
        except cf.TimeoutError:
            raise Unavailable(f"synthesis took longer than {timeout:g} s") from None

    def submit(
        self,
        text: str,
        audio: bytes,
        *,
        mode: str = "zero_shot",
        prompt_text: str = "",
        speed: float = 1.0,
        seed: int | None = None,
        timeout: float | None = None,
    ) -> Request:
        """`request.future` yields the samples; cancelling it frees all resources of the request.  timeout: for the
        analysis of a new voice, which this waits for."""
        if not 0.25 <= speed <= 4.0:
            raise RequestError("speed must be between 0.25 and 4")
        # First what can take long without the GPU being to blame.
        key = hashlib.sha256(audio).digest()
        if (voice := self._known_voice(key)) is None:
            voice = decode_audio(audio)
        pieces = self._pieces(mode, text, prompt_text, int(HARD_LIMIT * min(1.0, speed)))
        request = Request(speed)
        self._expect(request.future)
        try:
            request.prompt = voice if isinstance(voice, Prompt) else self._new_voice(key, *voice, timeout)
            request.parts = [None] * len(pieces)
            segments = self._segments(request, pieces, mode, seed)
        except BaseException:
            request.future.cancel()
            raise
        request.stamp("submit")
        with self._wake:
            self._incoming.extend(segments)
            self.counters["requests"] += 1
            self._wake.notify()
        return request

    def _expect(self, future: cf.Future) -> None:
        """From now on somebody waits for `future`.  It will be settled, even if the engine stops."""
        with self._wake:
            if self._closing:
                raise Unavailable("the engine is not running")
            if not self._outstanding():
                self.progress = time.monotonic()  # the clock of `trouble` starts
            self._open.add(future)
        # The callback must not refer to the request: it would become a reference cycle, and its audio would wait for
        # the garbage collector.
        future.add_done_callback(self._open.discard)

    def _segments(self, request: Request, pieces: list, mode: str, seed: int | None) -> list[_Segment]:
        prompt, speed = request.prompt, request.speed
        speech = prompt.tokens if mode == "zero_shot" else np.zeros(0, np.int64)
        seeds = np.random.SeedSequence(
            seed if seed is not None else int.from_bytes(os.urandom(16), "little")
        ).generate_state(len(pieces), np.uint64)
        limit = min(int(self.lm.max_new * min(1.0, speed)), FlowDecoder.MAX_FRAMES // 2 - len(prompt))
        segments = []
        for i, (head, ids) in enumerate(pieces):
            embedding = self.lm.prompt_embedding(head + ids, speech)
            room = min(limit, self.lm.max_tokens - len(embedding))
            if room < 8 * len(ids):  # speech needs 4 to 8 tokens per text token
                raise RequestError("the text that accompanies the voice prompt is too long")
            low, high = length_bounds(mode, head, ids)
            segments.append(
                _Segment(
                    request,
                    i,
                    embedding,
                    int(speech[-1]) if len(speech) else TASK,
                    min(low, limit),
                    min(high, limit),
                    int(seeds[i]),
                    self.attempts,
                )
            )
        return segments

    def _known_voice(self, key: bytes) -> Prompt | None:
        """key: hash of the recording"""
        with self._voices_lock:
            if key in self._voices:
                self._voices.move_to_end(key)
                self.counters["voice_hits"] += 1
                return self._voices[key]
        return None

    def _new_voice(self, key: bytes, samples: np.ndarray, rate: int, timeout: float | None = None) -> Prompt:
        """Has the GPU thread analyse a recording."""
        made: cf.Future[Prompt] = cf.Future()
        self._expect(made)
        with self._wake:
            self._recordings.append((made, samples, rate))
            self._wake.notify()
        try:
            prompt = made.result(timeout)
        finally:
            made.cancel()  # no effect once it is done
            del made  # an exception refers to this frame, and the future to the exception
        with self._voices_lock:
            self._voices[key] = prompt
            while len(self._voices) > self._voices_max:
                self._voices.popitem(last=False)
        return prompt

    def trouble(self, patience: float) -> str | None:
        """Why the engine has to be restarted, if it has to: it failed, or has something to do but completed nothing for
        `patience` seconds, or one batch of audio is not delivered for so long, whatever else goes on."""
        if self.fatal:
            return f"the engine stopped: {self.fatal}"
        busy = self._outstanding()  # before the look at the clock, which starts when work arrives
        idle = time.monotonic() - min(self.progress, self._delivering)
        return f"the engine made no progress for {idle:.0f} s" if busy and idle > patience else None

    def _outstanding(self) -> bool:
        """Whether the GPU has to complete something.  That can be for requests that nobody waits for any longer, and
        what the GPU thread is submitting at the moment is in none of the queues."""
        return bool(self._open or self._has_work() or self._rendering or not self._resting)

    def _has_work(self) -> bool:
        """Whether there is something to do for the GPU thread or to be awaited by it."""
        return bool(self._incoming or self._recordings or self._voice or self._running or self._spoken or self._limbo)

    def close(self) -> None:
        self._stop(Unavailable("the engine is shutting down"))
        for t in self._threads:
            t.join()
        with contextlib.suppress(RuntimeError):  # after an error, the GPU has nothing left to do
            self.stream.synchronize()
        self.text.close()

    def _pieces(self, mode: str, text: str, prompt_text: str, limit: int) -> list[tuple[list[int], list[int]]]:
        """[(ids that only condition the speech, ids to be spoken)] per segment, assembled like upstream's inference_*
        functions.  The model needs <|endofprompt|>; where upstream would fail without it, the standard system prompt is
        put in front."""
        if mode not in MODES:
            raise RequestError(f"unknown mode {mode!r}")
        # Without halves of surrogate pairs, which remain when a text is cut in the middle of an emoji.
        text, prompt_text = (t.encode("utf-8", "ignore").decode() for t in (text, prompt_text))
        literal = mode == "cross_lingual" and END_OF_PROMPT in text
        if literal:  # the text brings its own instructions; upstream does not normalise such a text
            head, _, text = text.partition(END_OF_PROMPT)
            head += END_OF_PROMPT
        elif mode == "cross_lingual":
            head = SYSTEM + END_OF_PROMPT
        elif END_OF_PROMPT in prompt_text:
            head = prompt_text
        else:
            head = (
                SYSTEM + END_OF_PROMPT + prompt_text
                if mode == "zero_shot"
                else f"{SYSTEM} {prompt_text}{END_OF_PROMPT}"
            )
        ids = self.text.encode(head)
        pieces = [(ids, spoken) for s in self.text.segments(text, limit, literal) if (spoken := self.text.encode(s))]
        if not pieces:
            raise RequestError("the text contains nothing that can be spoken")
        return pieces

    # ---- GPU thread ------------------------------------------------------------------------------
    @torch.inference_mode()
    def _gpu_loop(self) -> None:
        try:
            while self._wait_for_work():
                self._spent.clear()
                self._collect()
                busy = self._render()
                busy |= self._analyse()
                if self.lm.ahead <= self.chunk:  # the last chunk but one is complete
                    busy |= self._admit()
                    busy |= self._advance()
                cuda.flush(self.stream)
                if not busy:
                    time.sleep(5e-5)
        except BaseException as exc:
            self._fail(exc)
        self._finishing.put(None)

    def _wait_for_work(self) -> bool:
        """False when the engine closes."""
        while True:
            with self._wake:
                self._resting = True
                if self._wake.wait_for(lambda: self._has_work() or self._closing, IDLE_SECONDS):
                    self._resting = self._closing
                    return not self._closing
            # A segment that is too long for a graph makes the allocator grow by 2 GiB.  Others use this card, too.
            if not self._open and torch.cuda.memory_reserved() > self._usual_memory + SPARE_MEMORY:
                torch.cuda.empty_cache()

    def _analyse(self) -> bool:
        """Voice prompts, one at a time, so that the running segments get their turn in between."""
        if self._voice:
            made, prompt = self._voice
            if not prompt.arrived():
                return False
            prompt.tokens  # noqa: B018 - the first access is up to this thread
            self._voice, self.progress = None, time.monotonic()
            settle(made, prompt)
        with self._wake:
            if not self._recordings:
                return False
            made, samples, rate = self._recordings.popleft()
        try:
            self._voice = made, self.encoder(samples, rate)
        except Exception as exc:
            if cuda.out_of_memory(exc):
                exc = Unavailable(f"out of GPU memory: {exc.with_traceback(None)}")  # which keeps tensors in memory
                torch.cuda.empty_cache()
            elif isinstance(exc, RuntimeError):
                raise  # the GPU failed; everything else, such as PromptError, is the problem of this recording
            settle(made, exc.with_traceback(None))  # a traceback refers to this frame, and so to the recording
        return True

    def _collect(self) -> None:
        """Takes finished and abandoned segments out of the batch."""
        dropped, passed = {}, int(self.lm.passes[0])
        if passed != self._passed:  # segments may all be abandoned before they are finished
            self._passed, self.progress = passed, time.monotonic()
        for row, s in list(self._running.items()):
            word = int(self.lm.state[s.slot])
            if word >> 24:
                self._free.append(s.slot)
                del self._running[row]
                self.counters["speech_tokens"] += word & 0xFFFFFF
                if word >> 24 == DONE_LENGTH and self._try_again(s, "no_end"):
                    continue
                s.tokens = drop_long_silences(self.lm.tokens[s.slot, : word & 0xFFFFFF].copy())
                s.request.stamp("spoken")
                self._spoken.append(s)
            elif s.request.future.done():
                dropped[row] = s.slot
                del self._running[row]
        if dropped:  # chunks already submitted may still write to their slots
            idle = np.zeros((), ROW)
            idle["slot"] = -1
            self.lm.set_rows(dict.fromkeys(dropped, idle))
            self._limbo.append((self.stream.record_event(), list(dropped.values())))
        while self._limbo and self._limbo[0][0].query():
            self._free += self._limbo.popleft()[1]
        if self._running and self.lm.layout(max(self._running) + 1) != self.lm.layout(len(self._running)):
            moves, holes = [], (r for r in range(len(self._running)) if r not in self._running)
            for src in sorted(r for r in self._running if r >= len(self._running)):
                moves.append((next(holes), src))
            for dst, src in moves:
                self._running[dst] = self._running.pop(src)
            self.lm.move_rows(moves)

    def _try_again(self, s: _Segment, failure: str) -> bool:
        """False after the last attempt, which counts however it ends.  Both threads call this, and one attempt can fail
        in both ways: without an end and mute."""
        with self._wake:
            self.counters[f"attempts_{failure}"] += 1
            s.attempts -= 1
            if s.attempts <= 0:
                self.counters["segments_failed"] += s.attempts == 0
                return False
            s.seed = int(np.random.SeedSequence(s.seed).generate_state(1, np.uint64)[0])
            self._incoming.appendleft(s)
            self._wake.notify()
        return True

    def _render(self) -> bool:
        """Speech tokens -> audio for as many finished segments as fit into one batch."""
        batch = []
        while self._spoken:
            s = self._spoken[0]
            if not s.request.future.done():
                frames = [b.frames for b in batch] + [s.frames]
                if batch and (self.flow.tokens(frames) > self.render_budget or not self.flow.fits(frames)):
                    break
                batch.append(s)
            self._spoken.popleft()
        if not batch:
            return False
        try:
            with torch.cuda.stream(self.stream):
                self._submit_audio(batch)
        except RuntimeError as exc:
            if not cuda.out_of_memory(exc):
                raise
            # Another process took the memory: these requests fail, the engine lives.
            log.error("out of GPU memory while rendering %s frames", [s.frames for s in batch])
            reason = f"out of GPU memory: {exc.with_traceback(None)}"  # the traceback keeps tensors in memory
            torch.cuda.empty_cache()
            for s in batch:
                settle(s.request.future, Unavailable(reason))
        self.counters["flow_batches"] += 1
        self.counters["flow_segments"] += len(batch)
        return True

    def _submit_audio(self, batch: list[_Segment]) -> None:
        made = cuda.upload(np.concatenate([s.tokens for s in batch]).astype(np.int64))
        items = []
        for s, tokens in zip(batch, made.split([len(s.tokens) for s in batch])):
            prompt = s.request.prompt
            items.append((torch.cat([prompt.tokens_gpu, tokens]), prompt.mel, prompt.speaker))
        mels = self.flow.solve(items)
        for i, s in enumerate(batch):
            if s.request.speed != 1.0:
                mels[i] = F.interpolate(mels[i].T[None], size=int(len(mels[i]) / s.request.speed), mode="linear")[0].T
        for group in self.vocoder.batches([len(m) for m in mels]):
            wave, lengths = self.vocoder([mels[i] for i in group])
            pcm = (wave * 32768).to(torch.int16)  # truncates, like upstream's conversion
            host = cuda.page_locked(pcm.shape, torch.int16).copy_(pcm, non_blocking=True)
            done = torch.cuda.Event(blocking=True)
            done.record(self.stream)
            self._rendering.append(done)
            self._finishing.put((done, host, [(batch[i], n) for i, n in zip(group, lengths)]))

    def _admit(self) -> bool:
        """Moves waiting segments into the batch and fills their caches.  The others wait for that, so at most
        `prefill_budget` prompt tokens are admitted at a time, or a single segment."""
        joined, tokens = [], 0
        with self._wake:
            while self._incoming and self._free and len(self._running) + len(joined) < self.lm.MAX_ROWS:
                s = self._incoming[0]
                if not s.request.future.done():
                    if joined and tokens + len(s.embedding) > self.prefill_budget:
                        break
                    s.slot = self._free.pop()
                    joined.append(s)
                    tokens += len(s.embedding)
                self._incoming.popleft()
        if not joined:
            return False
        rows, updates = (r for r in range(self.lm.MAX_ROWS) if r not in self._running), {}
        for s, row in zip(joined, list(rows)):
            updates |= self.lm.start(row, s.slot, len(s.embedding) - 1, s.last_token, s.min_len, s.max_len, s.seed)
            self._running[row] = s
            s.request.times.setdefault("admit", time.perf_counter())
        self.lm.prefill([(s.slot, s.embedding[:-1]) for s in joined])
        self.lm.set_rows(updates)
        return True

    def _advance(self) -> bool:
        """Submits the next chunk of passes."""
        if not self._running:
            return False
        self.lm.decode(max(self._running) + 1, self.chunk)
        self.counters["chunks"] += 1
        self.counters["chunk_rows"] += len(self._running)
        return True

    # ---- completion ------------------------------------------------------------------------------
    def _finish_loop(self) -> None:
        try:
            for done, host, parts in iter(self._finishing.get, None):
                self._delivering = time.monotonic()
                done.synchronize()
                self.progress = time.monotonic()
                self._rendering.popleft()
                for row, (s, n) in zip(host, parts):
                    pcm = row[:n].numpy().copy()
                    if is_mute(pcm, s.request.prompt) and self._try_again(s, "mute"):
                        continue
                    s.request.deliver(s.index, pcm)
                    self.counters["segments"] += 1
                    self.counters["samples"] += n
                # PyTorch marks the freeing of pinned memory with an event on the stream that used it.  While the GPU
                # thread captures a graph there, that would spoil the event and make the next allocation fail.
                self._spent.append(host)
                del host, row
                self._delivering = math.inf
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

    # ---- start-up --------------------------------------------------------------------------------
    @torch.inference_mode()
    def _warm_up(self, calibrate: bool) -> None:
        """Captures the CUDA graphs that requests will need."""

        def speech_tokens():
            if calibrate:
                self.chunk = self.lm.calibrate()
            for layout in sorted({self.lm.layout(n + 1) for n in range(min(self.lm.slots, self.lm.MAX_ROWS))}):
                self.lm.graph("decode", *layout, self.chunk)
            for n in self.lm.BUCKETS:
                self.lm.graph("prefill", n * 8)

        def mel():
            for n in sorted({self.flow.bucket(n) for n in range(64, self.render_budget + 1, 64)}):
                self.flow.graph(n)

        for name, stage in (
            ("voice prompt", self.encoder.warm_up),
            ("speech tokens", speech_tokens),
            ("mel", mel),
            ("waveform", self.vocoder.warm_up),
        ):
            t = time.perf_counter()
            stage()
            torch.cuda.synchronize()
            torch.cuda.empty_cache()  # graphs keep their own memory; the rest was only for capturing
            free, total = torch.cuda.mem_get_info()
            log.info(
                "warm-up: %-13s %.1f s; %.2f GiB reserved, %.2f GiB of the card in use",
                name,
                time.perf_counter() - t,
                torch.cuda.memory_reserved() / 2**30,
                (total - free) / 2**30,
            )

    def _try_out(self) -> None:
        """Two real requests.  The first ones after a start take longer, and nobody should be served before everything
        has worked once."""
        t = np.arange(3 * encode.RATE) / encode.RATE
        voice = (10000 * np.sin(2 * np.pi * 150 * t + 3 * np.sin(2 * np.pi * 4 * t))).astype(np.int16)
        for text, audio in (("今天是3月5日。", encode.wav(voice)), ("It is 5 o'clock.", encode.mp3(voice))):
            self.synthesize(text, audio, prompt_text="你好。", seed=0)
        self._voices.clear()
        self.counters.clear()
