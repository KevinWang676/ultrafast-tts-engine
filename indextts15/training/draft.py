"""The draft network, which guesses the next tokens of speech from what the language model computes in three of its
layers.

  draft.py train MODEL_DIR VOICES.pt[,...] CORPUS.pt[,...] NET.pt --check CORPUS.pt [--minutes 85] [--init NET.pt]
  draft.py calibrate MODEL_DIR VOICES.pt[,...] CORPUS.pt[,...] NET.pt assets/draft.pt

The language model has verified the tokens up to position i, and h is what its layers 12, 20 and 24 made of the last one
of them.  It has led to token i + 1, which is known, too.  The network goes on from there, one token after another:

    y1 = fuse(h) + e(token i + 1),   a1 = think(y1),   head(a1) -> guess for token i + 2
    y2 = a1      + e(token i + 2),   a2 = think(y2),   head(a2) -> guess for token i + 3   ...

`train` lets it start at every position of the corpus at the same time and compares its predictions with the law from
which the language model draws.  The voices are varied by mixing them with others: the first networks had heard few
voices and guessed much worse for new ones.  `calibrate` rounds the four matrices to 4 bits.

It needs 16 GB of GPU memory.  A bad network could only make the engine slower: the language model checks every guess.
"""

from __future__ import annotations

import argparse
import copy
import math
import random
import time
from collections.abc import Callable, Iterator
from types import SimpleNamespace

import teacher
import torch
import torch.nn.functional as F
from teacher import PLACES, D, Teacher, V, batches, first_place, gptq, load, noise, rms, values
from torch import nn

from itts import draft

TAPS, WIDTH = (12, 20, 24), 5120  # layers of the language model, size of the hidden layer
FADE = 0.85  # weight of a guess against the one before


class Draft(nn.Module):
    def __init__(self, model: Teacher):
        """Begins as a network that takes h for the state that leads to the token after the next"""
        super().__init__()
        self.fuse = nn.Linear(len(TAPS) * D, D, bias=False)
        self.emb, self.pos, self.scale = nn.Embedding(V, D), nn.Embedding(PLACES, D), nn.Parameter(torch.tensor(0.3))
        self.fc, self.pr = nn.Linear(D, WIDTH), nn.Linear(WIDTH, D)
        self.head = nn.Linear(D, V, bias=False)
        w = {k: v.float() for k, v in model.w.items() if not k.startswith("gpt.h.")}
        with torch.no_grad():
            self.fuse.weight.zero_()[:, -D:].copy_(torch.eye(D))
            self.emb.weight.copy_(rms(w["mel_embedding.weight"]))
            self.pos.weight.copy_(w["mel_pos_embedding.emb.weight"] / w["mel_embedding.weight"].square().mean().sqrt())
            self.pr.weight.zero_(), self.pr.bias.zero_()
            self.head.weight.copy_(w["mel_head.weight"] * w["final_norm.weight"] * w["gpt.ln_f.weight"])

    def token(self, t: torch.Tensor, place: torch.Tensor) -> torch.Tensor:
        return self.scale * (self.emb(t) + self.pos(place.clamp_max(PLACES - 1)))

    def think(self, y: torch.Tensor) -> torch.Tensor:
        return rms(y + self.pr(F.gelu(self.fc(rms(y).to(y.dtype)), approximate="tanh"))).to(y.dtype)

    def unroll(self, z: SimpleNamespace, depth: int, thin: bool = False) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
        """For j = 1 ... depth: scores [B, K, V] of the token k + j, with every k [K] at the same time.  Token k is
        known: it was drawn from the state k of the language model.  thin: from the third guess on, only every other k
        counts"""
        k = torch.arange(z.tokens.shape[1], device="cuda")
        y = self.fuse(z.taps) + self.token(z.tokens, z.first + k)
        for j in range(1, depth + 1):
            if j == 3 and thin:
                some = slice(random.randrange(2), None, 2)
                y, a, k = y[:, some], a[:, some], k[some]  # noqa: F821 - a is there since the first step
            a = self.think(y)
            yield self.head(a), k
            y = a + self.token(F.pad(z.tokens, (0, j))[:, k + j], z.first + k + j)


@torch.no_grad()
def observe(model: Teacher, batch: list[dict], voices: dict, change: Callable = lambda x: x) -> SimpleNamespace:
    """What the language model computes for sentences whose tokens [B, N] are known.  n [B]: their numbers;  taps [B, N,
    3 D]: of the states from which they were drawn;  first [B, 1]: position embedding of the first one;  seeds [B];
    seen [B, N, V]: what the repetition penalty hits;  p, ids [B, N, 30]: the law of every token"""
    prompts, sizes = model.prompts(batch, voices, change), [len(s["tokens"]) for s in batch]
    B, N, T = len(batch), max(sizes), max(len(p) + n - 1 for p, n in zip(prompts, sizes))
    x, tokens = (
        torch.zeros(B, T, D, device="cuda", dtype=model.dtype),
        torch.zeros(B, N, dtype=torch.long, device="cuda"),
    )
    seen = torch.zeros(B, N + 1, V, dtype=torch.int16, device="cuda")
    for b, (p, n, s) in enumerate(zip(prompts, sizes, batch)):
        first = first_place(s["master"])
        x[b, : len(p)] = p
        x[b, len(p) : len(p) + n - 1] = model.speech(s["tokens"][:-1], list(range(first, first + n - 1)))
        tokens[b, :n] = torch.tensor(s["tokens"])
        seen[b, 0, : 1 if s["master"] else len(p)] = 1
    seen[:, 1:].scatter_(2, tokens[..., None], 1)
    start = torch.tensor([len(p) - 1 for p in prompts], device="cuda")
    at = (start[:, None] + torch.arange(N, device="cuda")).clamp_max(T - 1)[..., None].expand(-1, -1, D)
    taps = []
    for i, y in enumerate(model.layers(x), 1):
        if i in TAPS:
            taps.append(rms(y.gather(1, at)).to(model.dtype))
    seen = seen.cumsum(1, dtype=torch.int16)[:, :-1] > 0
    p, ids = teacher.law(model.head(model.norms(y.gather(1, at))).float(), seen)
    first = torch.tensor([[first_place(s["master"])] for s in batch], device="cuda")
    seeds, n = (torch.tensor(z, device="cuda") for z in ([s["seed"] for s in batch], sizes))
    p = p / p.sum(-1, keepdim=True)
    return SimpleNamespace(
        tokens=tokens, n=n, taps=torch.cat(taps, -1), first=first, seeds=seeds, seen=seen, p=p, ids=ids
    )


def wanted(z: SimpleNamespace, scores: torch.Tensor, k: torch.Tensor, j: int) -> tuple[tuple, torch.Tensor]:
    """Where the token k + j exists: (sentence, its number), and the scores for it; the network knows what was said
    before"""
    b, i = (k + j < z.n[:, None]).nonzero(as_tuple=True)
    where = b, k[i] + j
    return where, scores[b, i].float().masked_fill(z.seen[where], -1e4)


def loss(net: Draft, z: SimpleNamespace, depth: int) -> torch.Tensor:
    total = weights = 0
    for j, (scores, k) in enumerate(net.unroll(z, depth, thin=True), 1):
        where, scores = wanted(z, scores, k, j)
        guess = scores.log_softmax(-1).gather(-1, z.ids[where]).clamp_min(-25)
        total = total - FADE ** (j - 1) * (z.p[where] * guess).sum(-1).mean()
        weights += FADE ** (j - 1)
    return total / weights


@torch.no_grad()
def evaluate(net: Draft, model: Teacher, data: list[dict], voices: dict, depth: int = 8) -> tuple[str, float, float]:
    """How often the best guess is right, for the next tokens, if everything before them was guessed right.  Also the
    temperature at which the network judges its guesses best, and how often the right one is among its 16 best"""
    right, total, ranked = torch.zeros(depth), torch.zeros(depth), []
    for batch in batches(data, 14_000):
        z = observe(model, batch, voices)
        with torch.autocast("cuda", torch.bfloat16):
            for j, (scores, k) in enumerate(net.unroll(z, depth), 1):
                where, scores = wanted(z, scores, k, j)
                best, ids = scores.topk(64, -1)
                # The language model draws with known random numbers: the guess is what they make of the network's law
                best = (
                    best
                    - scores.logsumexp(-1, keepdim=True)
                    - noise(z.seeds[where[0], None], where[1][:, None], ids).log()
                )
                best, order = best.sort(-1, descending=True)
                hit = ids.gather(1, order) == z.tokens[where][:, None]
                right[j - 1] += hit[:, 0].sum().cpu()
                total[j - 1] += len(hit)
                if j <= 3:
                    ranked.append((best[::7, :16], hit[::7, :16]))
    best, hit = (torch.cat(x) for x in zip(*ranked))
    found = hit.any(1)

    def cost(tau: float) -> float:
        return -(best[found] / tau).log_softmax(-1)[hit[found]].mean().item()

    tau = min((i / 10 for i in range(3, 30)), key=cost)
    return " ".join(f"{100 * x:.1f}" for x in (right / total).tolist()), tau, found.float().mean().item()


def varied(voices: dict, share: float, rng: random.Random) -> Callable:
    """Moves the latents of a voice a part of the way to those of one or two others, or away from them"""
    splits = list(voices)

    def change(x: torch.Tensor) -> torch.Tensor:
        if rng.random() < share:
            for _ in range(rng.randint(1, 2)):
                others = voices[rng.choice(splits)]
                x = x + rng.uniform(-0.35, 0.6) * (others[rng.randrange(len(others))].float() - x)
        return x

    return change


def train(args, model: Teacher, voices: dict, data: list[dict]) -> None:
    rng = random.Random(0)
    random.seed(0)
    check, net = load(args.check), Draft(model).cuda()
    rng.shuffle(check)
    if args.init:
        net.load_state_dict(torch.load(args.init, weights_only=True)["weights"])
    mean = copy.deepcopy(net)  # a moving average of the weights is what counts in the end
    groups = [
        {"params": [p for p in net.parameters() if (p.dim() > 1) == big], "weight_decay": 0.01 * big}
        for big in (True, False)
    ]
    optimizer = torch.optim.AdamW(groups, betas=(0.9, 0.98), fused=True)

    def report(step: int, count: int) -> None:
        rates, tau, reach = evaluate(mean, model, check[:count], voices)
        minutes, now = (time.time() - start) / 60, total / max(1, step - last)
        print(f"{step} steps, {minutes:.0f} minutes: loss {now:.3f}, right guesses, %: {rates}", flush=True)
        torch.save({"weights": mean.state_dict(), "tau": tau, "reach": reach}, args.net)

    start, step, last, total, todo = time.time(), 0, 0, 0.0, []
    while (progress := (time.time() - start) / 60 / args.minutes) < 1:
        todo = todo or batches(data, args.tokens, rng)
        z = observe(model, todo.pop(), voices, varied(voices, args.mix, rng))
        for group in optimizer.param_groups:
            group["lr"] = args.rate * min(1, (step + 1) / 200) * (0.02 + 0.49 * (1 + math.cos(math.pi * progress)))
        with torch.autocast("cuda", torch.bfloat16):
            now = loss(net, z, args.depth)
        optimizer.zero_grad(set_to_none=True)
        now.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        optimizer.step()
        step, total = step + 1, total + now.item()
        with torch.no_grad():
            torch._foreach_lerp_(
                list(mean.parameters()), list(net.parameters()), 1 - min(0.9995, (step + 1) / (step + 10))
            )
        if step % args.report == 0:
            report(step, 300)
            last, total = step, 0.0
    report(step, 1200)


@torch.no_grad()
def calibrate(args, model: Teacher, voices: dict, data: list[dict]) -> None:
    """One matrix after another: each gets the inputs that the rounded ones before it produce"""
    trained, net = torch.load(args.net, weights_only=True), Draft(model).cuda()
    net.load_state_dict(trained["weights"])
    random.Random(0).shuffle(data)
    groups, codes = batches(data[:40_000], 14_000, random.Random(0)), {}
    for name in ("fuse", "fc", "pr", "head"):
        matrix = getattr(net, name)
        products, seen = (
            torch.zeros(matrix.in_features, matrix.in_features, device="cuda"),
            SimpleNamespace(j=1, rows=0.0),
        )

        def look(_, inputs, products=products, seen=seen):
            x = inputs[0][torch.arange(inputs[0].shape[1], device="cuda") + seen.j < seen.n[:, None]].float()
            products.addmm_(x.T, x, alpha=FADE ** (seen.j - 1))
            seen.rows += FADE ** (seen.j - 1) * len(x)

        hook = matrix.register_forward_pre_hook(look)
        for batch in groups:
            z = observe(model, batch, voices)
            seen.j, seen.n = 1, z.n
            with torch.autocast("cuda", torch.bfloat16):
                for _ in net.unroll(z, 1 if name == "fuse" else 8):
                    seen.j += 1
            if seen.rows >= args.rows:
                break
        hook.remove()
        products /= seen.rows
        w = matrix.weight.float()
        codes[name] = gptq(w, products, 4, 0.01)
        nearest = draft.values(*draft.nearest(w))

        def level(v, w=w, products=products) -> float:
            """Error of the outputs, dB"""
            d = v - w
            return 10 * torch.log10(((d @ products) * d).sum() / ((w @ products) * w).sum()).item()

        rounded = values(*codes[name], 4)
        print(
            f"{name}: error of the products {level(rounded):.1f} dB, with nearest rounding {level(nearest):.1f} dB",
            flush=True,
        )
        matrix.weight.copy_(rounded)
    torch.save(
        draft.compress(net.state_dict(), codes, layers=TAPS, tau=args.tau or trained["tau"], reach=trained["reach"]),
        args.out,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    for command in (train, calibrate):
        p = sub.add_parser(command.__name__)
        for name in ("model_dir", "voices", "corpus", "net"):
            p.add_argument(name)
        if command is train:
            p.add_argument("--check", required=True, help="sentences and voices that are not used for training")
            p.add_argument("--init", help="goes on with this network")
            p.add_argument("--minutes", type=float, default=85)
            p.add_argument("--rate", type=float, default=6e-4)
            p.add_argument("--mix", type=float, default=0.7, help="share of the sentences whose voice is varied")
            p.add_argument("--depth", type=int, default=6)
            p.add_argument("--tokens", type=int, default=24_000, help="positions of a batch")
            p.add_argument("--report", type=int, default=1500)
        else:
            p.add_argument("out")
            p.add_argument("--rows", type=int, default=1_000_000)
            p.add_argument(
                "--tau", type=float, help="temperature of the guesses; the one that training found, if not given"
            )
    args = ap.parse_args()
    torch.set_float32_matmul_precision("high")
    model = Teacher(args.model_dir, torch.bfloat16)
    voices = {k: v for path in args.voices.split(",") for k, v in torch.load(path, weights_only=True).items()}
    {"train": train, "calibrate": calibrate}[args.command](args, model, voices, load(args.corpus))
