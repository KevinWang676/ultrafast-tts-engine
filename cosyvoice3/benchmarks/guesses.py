"""How many tokens should be guessed per pass?  guesses.py MODEL_DIR JOBS.jsonl [SEQUENCES...]

Speech tokens per millisecond for so many sequences at a time (default: 1 to 32) and every possible number of guesses,
with real texts and voices, on an idle GPU.  The fastest ones belong into SpeechLM.guesses.  They all yield the same
tokens.
"""

import sys
import time
from pathlib import Path

import numpy as np
import torch
import workload

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cv3.engine import Engine
from cv3.lm import GUESSES
from cv3.prompt import decode_audio

TOKENS, SEQUENCES = 110, 64  # length of a run, and how many are measured (at least) for every combination


def prompts(engine: Engine, path: str) -> list[tuple[np.ndarray, int]]:
    """(embeddings, last token) of sentences for which the model makes more than TOKENS tokens"""
    out = []
    for job in workload.sample(path, 400):
        pieces = engine._pieces("zero_shot", job["text"], job["prompt_text"], 200)
        if len(pieces) == 1 and 35 <= len(pieces[0][1]) <= 120 and len(out) < SEQUENCES:
            with open(job["audio"], "rb") as f:
                voice = engine._new_voice(job["audio"].encode(), *decode_audio(f.read()))
            head, spoken = pieces[0]
            out.append((engine.lm.prompt_embedding(head + spoken, voice.tokens), int(voice.tokens[-1])))
    return out


def run(lm, part: list[tuple[np.ndarray, int]], guesses: int, seed: int) -> tuple[int, float, int]:
    """(tokens, seconds, passes) of the first TOKENS tokens of every sequence"""

    def made() -> np.ndarray:
        return lm.state[: len(part)] & 0xFFFFFF

    lm.prefill([(slot, embedding[:-1]) for slot, (embedding, _) in enumerate(part)])
    rows = {}
    for slot, (embedding, last) in enumerate(part):
        rows |= lm.start(slot, slot, len(embedding) - 1, last, 4 * TOKENS, 4 * TOKENS, seed + slot)
    lm.set_rows(rows)
    lm.decode(len(part), 2, guesses)
    lm.stream.synchronize()
    before, passes, start = made().sum(), 0, time.perf_counter()
    while made().mean() < TOKENS:
        lm.decode(len(part), 2, guesses)
        passes += 2
        while lm.ahead > 2:
            lm.stream.query()
    lm.stream.synchronize()
    return made().sum() - before, time.perf_counter() - start, passes


if __name__ == "__main__":
    model, jobs, *counts = sys.argv[1:]
    engine = Engine(model, str(Path(__file__).resolve().parents[1] / "assets"), chunk=2)
    lm, pool = engine.lm, prompts(engine, jobs)
    with torch.inference_mode():
        for n in map(int, counts or range(1, 33)):
            results = {}
            for guesses in range(min(GUESSES, lm.MAX_ROWS // n - 1) + 1):
                run(lm, pool[:n], guesses, 0)  # captures the graph
                runs = [
                    run(lm, [pool[(i + k) % len(pool)] for k in range(n)], guesses, 1000 * i)
                    for i in range(0, SEQUENCES, n)
                ]
                tokens, seconds, passes = map(sum, zip(*runs))
                results[guesses] = tokens / seconds / 1e3, seconds / passes * 1e6, tokens / passes / n
            best = max(results, key=results.get)
            print(
                f"{n:2d} sequences, {best} guesses:",
                ", ".join(f"{k}: {r[0]:.2f}/ms ({r[1]:.0f} us, {r[2]:.2f})" for k, r in results.items()),
                flush=True,
            )
    engine.close()
