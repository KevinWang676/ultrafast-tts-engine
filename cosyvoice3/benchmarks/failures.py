"""Does the model fail more often in the engine than in fp32?

  failures.py MODEL_DIR JOBS.jsonl ID... [--count 192] [--nearest]

Sometimes the model finds no end, makes no sound, or ends before half of the usual length.  Counting such clips cannot
show small differences, because the tokens are drawn at random.  Here every sequence of tokens, `count` from the engine
and as many from the model in fp32, gets its exact probability under both language models.  Weighted with these, all
sequences together estimate how often each of the two fails, and most of the chance is the same in both estimates and
cancels (importance sampling from the mixture of both).  Early ends are too rare even for that: what counts is not how
many there are, but how probable they were at every step of every sequence.  The method is checked with "any (0)", which
counts all sequences: the difference has to be 0 within the error.

Give the ids of texts on which the model fails often: a difference shows there first.  `--nearest` rounds the weights
of the engine to the nearest integers, without assets/rounding.pt.
"""

import argparse
import math
import sys
from pathlib import Path

import numpy as np
import torch
import workload

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "training")]
from teacher import Teacher, load  # noqa: E402

from cv3.engine import Engine, drop_long_silences, is_mute, length_bounds  # noqa: E402
from cv3.lm import CODES, SPEECH_VOCAB, SpeechLM  # noqa: E402
from cv3.prompt import decode_audio  # noqa: E402

END, NONE = CODES, SPEECH_VOCAB  # the end in the results of `law`; no token yet in `recent`


def law(logits: torch.Tensor, recent: torch.Tensor, early: torch.Tensor) -> torch.Tensor:
    """Probability of every speech token and of the end [n, CODES + 1] under upstream's sampling rule, ras_sampling: a
    token is drawn from the most probable ones, which make up 80 %, 25 at the most.  If it occurs among the last ten, it
    is drawn again, from all others.  logits [n, V], recent [n, 10], early [n]: whether it is too early for the end."""
    p = logits.to(torch.float64, copy=True)
    p[early, CODES:] = -math.inf
    p = p.softmax(-1)
    top, order = p.sort(dim=-1, descending=True, stable=True)
    keep = top.cumsum(-1) - top < 0.8
    keep[:, 25:] = False
    q = torch.zeros_like(p).scatter_(-1, order, top * keep)
    q /= q.sum(-1, keepdim=True)
    seen = torch.zeros(len(p), SPEECH_VOCAB + 1, dtype=torch.bool, device=p.device)
    seen = seen.scatter_(-1, recent, True)[:, :SPEECH_VOCAB]
    again = q * seen / (1 - p)
    p = q * ~seen + p * (again.sum(-1, keepdim=True) - again)
    return torch.cat([p[:, :CODES], p[:, CODES:].sum(-1, keepdim=True)], -1)


def probabilities(
    logits: torch.Tensor, sequences: list[np.ndarray], low: int, high: int, half: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """For each sequence, the logarithm of its probability, and the sum of the probabilities that it ends before it has
    `half` tokens.  After `high` tokens it stops without having reached its end.  logits [sequences, steps, V]"""
    count, steps, _ = logits.shape
    tokens = torch.full((count, steps + 11), NONE)
    for row, s in zip(tokens, sequences):
        row[10 : 10 + len(s)] = torch.from_numpy(s)
        row[10 + len(s)] = END if len(s) < high else NONE
    recent, tokens = tokens.unfold(1, 10, 1)[:, :steps].cuda(), tokens[:, 10 : 10 + steps].cuda()
    whole, early = torch.zeros(2, count, dtype=torch.float64, device="cuda")
    for part in (tokens != NONE).nonzero().split(1024):
        i, step = part.unbind(1)
        p = law(logits[i, step], recent[i, step], step < low)
        whole.index_add_(0, i, p.gather(1, tokens[i, step][:, None])[:, 0].log())
        early.index_add_(0, i, p[:, END] * (step < half))
    return whole, early


@torch.inference_mode()
def generate(teacher: Teacher, prompt: torch.Tensor, low: int, high: int, count: int) -> list[np.ndarray]:
    """Sequences of the model in fp32"""
    x, cache, done = prompt.expand(count, -1, -1), [], torch.zeros(count, dtype=torch.bool, device="cuda")
    made = torch.full((count, 10), NONE, device="cuda")
    for step in range(high):
        logits = teacher.logits(x, torch.arange(1, count + 1, device="cuda") * x.shape[1] - 1, cache)
        token = law(logits, made[:, -10:], torch.full((count,), step < low, device="cuda")).multinomial(1)
        done |= token[:, 0] == END
        if done.all():
            break
        made = torch.cat([made, torch.where(done[:, None], END, token)], 1)
        x = teacher.speech[made[:, -1:]]
    return [s[s != END] for s in made[:, 10:].cpu().numpy()]


def mute(engine: Engine, voice, sequences: list[np.ndarray]) -> list[bool]:
    out = []
    for s in sequences:
        s = torch.from_numpy(drop_long_silences(s)).cuda()
        if len(s):
            mel = engine.flow.solve([(torch.cat([voice.tokens_gpu, s]), voice.mel, voice.speaker)])
            wave, (samples,) = engine.vocoder(mel)
            out.append(is_mute((wave[0, :samples] * 32768).to(torch.int16).cpu().numpy(), voice))
        else:
            out.append(True)
    return out


def on_the_edge(log_p: torch.Tensor, log_q: torch.Tensor) -> torch.Tensor:
    """Which sequences are impossible under the model that they were drawn from.  It happens to a token on the very edge
    of the 80 %, because the probabilities are not computed in the same batches here as when it was drawn."""
    half = len(log_p) // 2
    return torch.cat([log_p[:half], log_q[half:]]) == -math.inf


def difference(
    event_p: torch.Tensor, event_q: torch.Tensor, log_p: torch.Tensor, log_q: torch.Tensor
) -> tuple[float, float]:
    """How much more probable an event is under q than under p, in percentage points, and the standard error.  event_p
    and event_q say for each sequence whether it is one, or how probable one was on the way under p and under q.  The
    first half of the sequences was drawn from p, the other one from q.  Those on the edge count as equally probable."""
    mixture = torch.logaddexp(log_p, log_q) - math.log(2)
    value = event_q * (log_q - mixture).exp() - event_p * (log_p - mixture).exp()
    value = value.masked_fill(on_the_edge(log_p, log_q), 0)
    spread = sum(half.var().item() for half in value.chunk(2)) / len(value)
    return 100 * value.mean().item(), 100 * math.sqrt(spread / 2)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model")
    ap.add_argument("jobs")
    ap.add_argument("ids", nargs="+")
    ap.add_argument("--count", type=int, default=192)
    ap.add_argument("--nearest", action="store_true")
    args = ap.parse_args()
    engine, teacher = Engine(args.model, str(ROOT / "assets"), attempts=1), Teacher(args.model)
    lm = SpeechLM(load(f"{args.model}/llm.pt"), load(ROOT / "assets/draft.pt")) if args.nearest else engine.lm
    jobs, rng = {j["id"]: j for j in workload.jobs(args.jobs)}, np.random.default_rng(0)
    torch.manual_seed(0)
    table: dict[str, list] = {}
    edge = 0
    for job in [jobs[i] for i in args.ids]:
        ((head, spoken),) = engine._pieces(job["mode"], job["text"], job.get("prompt_text", ""), 200)  # one segment
        voice = engine._new_voice(job["id"].encode(), *decode_audio(Path(job["audio"]).read_bytes()))
        speech = voice.tokens if job["mode"] == "zero_shot" else voice.tokens[:0]
        (low, high), text = length_bounds(job["mode"], head, spoken), head + spoken
        prompt, sequences = teacher.embed(text, speech)[None], []
        while len(sequences) < args.count:
            sequences += generate(teacher, prompt, low, high, min(64, args.count - len(sequences)))
        while len(sequences) < 2 * args.count:
            n = min(32, 2 * args.count - len(sequences))
            made = lm.generate([(text, speech.tolist())] * n, [low] * n, [high] * n, rng.integers(0, 2**62, n).tolist())
            sequences += [s.astype(np.int64) for s in made]
        half = int(np.median([len(s) for s in sequences[: args.count]]) / 2)
        of_p, of_q, start = [], [], prompt.shape[1] - 1
        for i in range(0, len(sequences), 16):
            part = sequences[i : i + 16]
            steps = min(high, max(map(len, part)) + 1)
            x, q = torch.zeros(len(part), start + steps, prompt.shape[2], device="cuda"), []
            for row, s in zip(x, part):
                given = teacher.embed(text, np.concatenate([speech, s[: steps - 1]]))
                row[: len(given)] = given
                logits = lm.score(given.cpu().numpy())[start:]
                q.append(torch.nn.functional.pad(logits, (0, 0, 0, steps - len(logits))))
            at = torch.arange(len(part) * (start + steps), device="cuda").view(len(part), -1)[:, start:].flatten()
            p = teacher.logits(x, at).view(len(part), steps, -1)
            of_p.append(torch.stack(probabilities(p, part, low, high, half)))
            of_q.append(torch.stack(probabilities(torch.stack(q), part, low, high, half)))
        (log_p, early_p), (log_q, early_q) = torch.cat(of_p, 1), torch.cat(of_q, 1)
        edge += on_the_edge(log_p, log_q).sum().item()
        endless = torch.tensor([float(len(s) >= high) for s in sequences], device="cuda")
        silent = torch.tensor(mute(engine, voice, sequences), dtype=torch.float64, device="cuda")
        events = {
            "no end": (endless, endless),
            "mute": (silent, silent),
            "early end": (early_p, early_q),
            "any (0)": (torch.ones_like(log_p), torch.ones_like(log_q)),
        }
        line = []
        for name, (event_p, event_q) in events.items():
            change, error = difference(event_p, event_q, log_p, log_q)
            rate = 100 * event_p[: args.count].mean().item()
            table.setdefault(name, []).append((rate, change, error))
            line.append(f"{name} {rate:.3g} %, engine {change:+.2g} ± {error:.2g}")
        print(f"{job['id']}: " + "; ".join(line), flush=True)
    print(f"\nmean of {len(args.ids)} texts with {args.count} sequences from each of the two:")
    for name, rows in table.items():
        rate, change, error = np.array(rows).T
        error = math.sqrt((error**2).sum()) / len(rows)
        print(f"{name:9s} fp32 {rate.mean():8.4f} %, engine {change.mean():+.4f} ± {error:.4f} percentage points")
    print(f"{edge} sequences are on the edge of what is possible, and count as equally probable")
    engine.close()


if __name__ == "__main__":
    main()
