"""8-bit weights for the decoder: rounding.py MODEL_DIR VOICES.pt[,...] CORPUS.pt[,...] assets/rounding.pt [--check
CORPUS.pt [--finished]]

Each weight gets one of the integers near its exact value, such that the errors of the products make up for each other
for the inputs that occur when the language model speaks the corpus (GPTQ).  Takes a few minutes and 8 GB of GPU
memory.

--check compares the law of every token with that of the published model in fp32: Kullback-Leibler divergence, how often
another token is drawn with the same random number, and whether the laws are shifted in some direction.  It does so for
the decoder as it is, with these weights and its 8-bit cache, for weights rounded to the nearest integers, and for fp16
as in upstream.  --finished: does nothing but this, with an OUT that exists.
"""

from __future__ import annotations

import argparse
import copy
import random
from collections.abc import Iterator

import torch
from teacher import LAYERS, STOP, Teacher, eight_bits, first_place, gptq, load, noise, values
from teacher import law as law_of

from itts import rounding

BITS = 8


class Decoder(Teacher):
    """The language model for one sentence.  Its prompt always gets the exact weights, as in the engine, which computes
    prompts with more bits.  rounded {name: [out, in]}: for the tokens of speech; the cache then has 8 bits.
    see(name, x): gets the inputs [n, in] of every matrix there"""

    rounded: dict[str, torch.Tensor] = {}
    see = None

    def matrices(self) -> Iterator[tuple[str, torch.Tensor]]:
        """The exact weights of what gets rounded, [out, in]"""
        for name in rounding.names(LAYERS):
            yield name, self.w[name] if name == "mel_head.weight" else self.w[name].T.contiguous()

    def inputs(self, s: dict, voices: dict) -> torch.Tensor:
        """The prompt, whose last position leads to the first token, and all tokens but the last one"""
        prompt, first = self.prompts([s], voices)[0], first_place(s["master"])
        self.start = len(prompt) - 1
        speech = self.speech(s["tokens"][:-1], list(range(first, first + len(s["tokens"]) - 1)))
        return torch.cat([prompt, speech])[None]

    def kept(self, x):
        return eight_bits(x) if self.rounded else x

    def product(self, x, name):
        if self.see:
            self.see(name + ".weight", x[0, self.start :])
        y = super().product(x, name)
        if (w := self.rounded.get(name + ".weight")) is not None:
            y[0, self.start :] = x[0, self.start :] @ w.T + self.w[name + ".bias"]
        return y

    def logits_of(self, s: dict, voices: dict) -> torch.Tensor:
        *_, x = self.layers(self.inputs(s, voices))
        x = self.norms(x[0, self.start :])
        if self.see:
            self.see("mel_head.weight", x)
        w = self.rounded.get("mel_head.weight")
        return self.head(x) if w is None else x @ w.T


def nearest(w: torch.Tensor) -> torch.Tensor:
    """The same weights, each rounded to the nearest integer"""
    x = w.unflatten(1, (-1, rounding.BLOCK))
    scales = (x.abs().amax(-1, keepdim=True) / 127).half().float()
    return ((x / scales).round().clamp(-127, 127) * scales).flatten(1)


def calibrate(model: Decoder, data: list[dict], voices: dict, most: int) -> dict[str, dict]:
    """The rounding for the inputs of `most` tokens"""
    products, rows = {}, 0

    def see(name: str, x: torch.Tensor) -> None:
        if name not in products:
            products[name] = torch.zeros(x.shape[1], x.shape[1], device="cuda")
        products[name].addmm_(x.T, x)

    model.see = see
    for s in data:
        model.logits_of(s, voices)
        rows += len(s["tokens"])
        if rows >= most:
            break
    model.see = None
    print(f"inputs of {rows:,} tokens", flush=True)
    return {
        name: rounding.compress(w, *gptq(w, products.pop(name) / rows, BITS, 0.003)) for name, w in model.matrices()
    }


def compare(exact: Decoder, model: Decoder, data: list[dict], voices: dict) -> str:
    """The laws of `model` along the sentences of `data`, held against those of `exact`"""
    rows = []
    for s in data:
        tokens = torch.tensor(s["tokens"], device="cuda")
        logits = [m.logits_of(s, voices).float() for m in (exact, model)]
        seen = torch.zeros_like(logits[0], dtype=torch.int16)
        seen[1:].scatter_(1, tokens[:-1, None], 1)
        seen[0, : 1 if s["master"] else exact.start + 1] = 1
        seen = seen.cumsum(0) > 0
        steps, drawn, laws = torch.arange(len(tokens), device="cuda")[:, None], [], []
        for x in logits:
            p, ids = law_of(x, seen)
            drawn.append(ids.gather(1, (p / noise(s["seed"], steps, ids)).argmax(-1, keepdim=True)))
            laws.append(torch.zeros_like(x).scatter_(1, ids, p / p.sum(-1, keepdim=True)))
        p, q = (x.log_softmax(-1) for x in logits)
        entropy = [-(x * x.clamp_min(1e-30).log()).sum(-1).mean() for x in laws]
        ends = (laws[1] - laws[0])[:, STOP]
        rows.append(
            torch.stack([(p.exp() * (p - q)).sum(), (drawn[0] != drawn[1]).sum()]).tolist()
            + torch.stack([entropy[1] - entropy[0], ends[:-1].sum(), ends[-1]]).tolist()
        )
    x, total = torch.tensor(rows), sum(len(s["tokens"]) for s in data)
    divergence, other = (x[:, :2].sum(0) / total).tolist()
    a, b, c = (f"{m:+.6f} ± {e:.6f}" for m, e in zip(x[:, 2:].mean(0), x[:, 2:].std(0) / len(x) ** 0.5))
    return (
        f"divergence {divergence:.2e}, another token {100 * other:.2f} % of {total:,}; shift of the entropy {a} nats,"
        f" of the expected number of ends before the end {b}, of the probability of the end there {c}"
    )


@torch.inference_mode()
def main(args) -> None:
    model = Decoder(args.model_dir)
    voices = {k: v for path in args.voices.split(",") for k, v in torch.load(path, weights_only=True).items()}
    if not args.finished:
        data = load(args.corpus)
        random.Random(0).shuffle(data)
        torch.save(calibrate(model, data, voices, args.rows), args.out)
    if args.check:
        held_out, small = load(args.check), torch.load(args.out, weights_only=True)
        random.Random(1).shuffle(held_out)
        rounded, half = copy.copy(model), Decoder(args.model_dir, torch.half)
        for what, change in (
            ("calibrated", lambda name, w: values(*rounding.restore(w, small[name]), BITS)),
            ("nearest integers", lambda name, w: nearest(w)),
        ):
            rounded.rounded = {name: change(name, w) for name, w in model.matrices()}
            print(f"{what}: {compare(model, rounded, held_out[: args.count], voices)}", flush=True)
        print(f"fp16: {compare(model, half, held_out[: args.count], voices)}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("model_dir", "voices", "corpus", "out"):
        ap.add_argument(name)
    ap.add_argument("--check")
    ap.add_argument("--finished", action="store_true")
    ap.add_argument("--count", type=int, default=60, help="sentences for the check")
    ap.add_argument("--rows", type=int, default=300_000, help="tokens whose inputs are used")
    main(ap.parse_args())
