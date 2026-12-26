"""Decides which weights of a CosyVoice 3 language model are rounded up and which down (assets/rounding.pt).

  rounding.py MODEL_DIR CORPUS.pt DEV.pt OUT.pt [--count 640]

CORPUS.pt and DEV.pt come from `draft.py corpus`, with different voices and texts.  `count` sequences of the first one
show the inputs of the matrices, the second one is for measuring the result.  Takes two minutes on an RTX 4090.

The engine keeps the weights as 10-bit integers with a step size for every 64 of them.  Rounding each weight to the
nearest integer has the least error in the weights, but not in the products: the inputs of a matrix are correlated, and
their mean is not zero, so some errors always add up.  In this model the result was a small systematic shift: on texts
that are difficult for it, 13.3 % of the segments had no end instead of 12.7 % (docs/ACCEPTANCE.md).  GPTQ
(Frantar et al., https://arxiv.org/abs/2210.17323) takes the inputs into account.  It rounds the weights of a row one
after the other, and changes those that are left so that they make up for the error as well as they can.  Here every
weight only has the choice between the two integers next to it, so one bit per weight is enough to store the result.
The file fits the step sizes of `cv3.lm.step_sizes`: when they change, it has to be made again.
"""

import argparse
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from teacher import Teacher, load  # noqa: E402

from cv3.lm import SpeechLM, matrices, step_sizes  # noqa: E402

BITS = 10
TOP = (1 << (BITS - 1)) - 1


def second_moments(teacher: Teacher, sequences: list) -> dict[tuple[str, int], torch.Tensor]:
    """E[x x^T] of the inputs x of every matrix, by name and layer"""
    moments, count = {}, 0

    def see(name, layer, x):
        x = x.reshape(-1, x.shape[-1])
        if (name, layer) not in moments:
            moments[name, layer] = torch.zeros(x.shape[1], x.shape[1], device="cuda")
        moments[name, layer].addmm_(x.T, x)

    for text, prompt, made in sequences:
        x = teacher.embed(text, np.concatenate([prompt, made]))
        teacher.states(x[None], torch.arange(len(x), device="cuda"), see=see)
        count += len(x)
    return {key: m / count for key, m in moments.items()}


def round_up(w: torch.Tensor, moment: torch.Tensor, damping: float = 0.01, block: int = 128) -> torch.Tensor:
    """[R, C] -> [R, C]: whether a weight takes the integer above it instead of the one below"""
    step, columns = step_sizes(w, BITS), w.shape[1]
    integer = (w.reshape(len(w), -1, 64) / step).floor()
    below, above = ((q.clamp(-TOP - 1, TOP) * step).reshape(w.shape) for q in (integer, integer + 1))
    order = moment.diagonal().argsort(descending=True)  # the last ones have nobody to make up for their errors
    h = moment[order][:, order].double()
    h.diagonal().add_(damping * h.diagonal().mean())
    u = torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(h)), upper=True).float()
    w, below, above = w[:, order], below[:, order], above[:, order]
    up = torch.empty_like(w, dtype=torch.bool)
    for a in range(0, columns, block):
        b, errors = min(a + block, columns), []
        for j in range(a, b):
            up[:, j] = (above[:, j] - w[:, j]).abs() <= (w[:, j] - below[:, j]).abs()
            errors.append((w[:, j] - torch.where(up[:, j], above[:, j], below[:, j])) / u[j, j])
            w[:, j:b] -= errors[-1][:, None] * u[j, j:b]
        w[:, b:] -= torch.stack(errors, 1) @ u[a:b, b:]
    return up[:, order.argsort()]


def divergence(teacher: Teacher, lm: SpeechLM, sequences: list) -> float:
    """KL divergence of the engine's predictions from those of the model in fp32, mean over the generated tokens"""
    total = count = 0
    for text, prompt, made in sequences:
        speech, n = np.concatenate([prompt, made]), len(made) + 1
        x = teacher.embed(text, speech)
        p = teacher.logits(x[None], torch.arange(len(x) - n, len(x), device="cuda"))
        q = lm.score(lm.prompt_embedding(text.tolist(), speech.tolist()))[-n:]
        p, q = p.double().log_softmax(-1), q.double().log_softmax(-1)
        total += (p.exp() * (p - q)).sum().item()
        count += n
    return total / count


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("model", "corpus", "dev", "out"):
        ap.add_argument(name)
    ap.add_argument("--count", type=int, default=640)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng, start = random.Random(args.seed), time.time()

    def some(path, count):
        return rng.sample([s for s in torch.load(path, weights_only=False) if len(s[2]) >= 40], count)

    teacher, corpus = Teacher(args.model), some(args.corpus, args.count)
    moments, tokens = second_moments(teacher, corpus), sum(sum(map(len, s)) for s in corpus)
    print(f"{args.count} sequences, {tokens} tokens; {time.time() - start:.0f} s", flush=True)
    sd, out = load(f"{args.model}/llm.pt"), {}
    for name, layer, w in matrices(sd):
        w = w.cuda()
        packed = np.packbits(round_up(w, moments.pop((name, layer))).cpu().numpy(), axis=1, bitorder="little")
        out.setdefault(name, []).append(torch.from_numpy(packed))
        out.setdefault(f"{name}_sum", []).append(w.abs().sum(dtype=torch.float64).cpu())  # tells which model it is for
    rounding = {name: torch.stack(parts) for name, parts in out.items()}
    torch.save(rounding, args.out)
    print(f"{args.out}: {Path(args.out).stat().st_size / 1e6:.0f} MB; {time.time() - start:.0f} s", flush=True)
    dev = some(args.dev, 160)
    for what, choice in (("nearest", None), ("chosen", rounding)):
        kl = divergence(teacher, SpeechLM(sd, rounding=choice, slots=1), dev)
        print(f"KL divergence from fp32 on {len(dev)} other sequences, {what} integers: {kl:.2e}", flush=True)


if __name__ == "__main__":
    main()
