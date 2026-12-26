"""Makes the draft network (assets/draft.pt) for a CosyVoice 3 language model.

  draft.py corpus MODEL_DIR VOICES.tsv TEXTS.txt OUT.pt [--count 50000]
      speech token sequences made by the engine's language model
  draft.py features MODEL_DIR CORPUS.pt OUT_DIR
      what the draft network sees and should predict
  draft.py train MODEL_DIR TRAIN_DIR DEV_DIR OUT.pt [--steps 14000]
      training; about ten minutes on an RTX 4090

VOICES.tsv has lines of `path of a recording <tab> transcript`, TEXTS.txt one sentence or paragraph per line.  Use other
voices and texts for the development set.  The network in assets/ was made from 50,000 sequences (12.7 million tokens):
4,800 voices of the training sets of FLEURS (Chinese and English) reading sentences of Wikipedia, WMT24, OPUS and
FLEURS.  It needs 40 GB of disk space and as much memory for the page cache.

The network guesses speech tokens, which the language model then verifies, so it changes the speed of the engine but not
its output.  It works on the normalised residual streams h_1 .. h_3 behind three layers of the language model, all of
the last verified position:

  x_0 = rms(W [h_1; h_2; h_3])        x_j = f(rms(x_{j-1}) + E[token_j])        law of token_{j+1} = softmax(H rms(x_j))

with one gated block f(y) = y + D (silu(G rms(y)) * U rms(y)).  The engine draws tokens as winners of a race between
exponential variables whose noise depends only on the request's seed, the position and the token.  Drawing from the
draft's law with the same noise yields the same token most of the time; `evaluate` simulates exactly that.
Cross-entropy proved to be as good an objective as the probability of a match itself.
"""

import argparse
import math
import os
import queue
import random
import sys
import threading
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from teacher import Teacher, load, rms  # noqa: E402

from cv3.lm import CODES, DIM, FFN, SpeechLM  # noqa: E402

LAYERS_SEEN = (12, 20, 24)  # found by comparing subsets of 4, 8, 12, 16, 20 and 24
GUESSES, TOP = 5, 64  # guesses per pass; tokens of each law that are kept
SYSTEM = "You are a helpful assistant."
INSTRUCTIONS = (
    "请用开心的语气说这句话。",
    "请用广东话表达。",
    "用尽可能快地语速说一句话。",
    "请非常伤心地说一句话。",
    "请用四川话说这句话。",
)


# ---- corpus --------------------------------------------------------------------------------------
def corpus(args) -> None:
    from cv3.prompt import PromptEncoder, PromptError, decode_audio
    from cv3.text import END_OF_PROMPT, TextFrontend

    rng = random.Random(args.seed)
    text = TextFrontend(f"{args.model}/CosyVoice-BlankEN", f"{Path(__file__).resolve().parents[1]}/assets/grammars")
    encoder, voices = PromptEncoder(args.model), []
    with open(args.voices, encoding="utf-8") as f:
        recordings = [line.rstrip("\n").split("\t") for line in f]
    for path, transcript in recordings:
        try:
            voices.append((transcript, encoder(*decode_audio(Path(path).read_bytes())).tokens.tolist()))
        except PromptError as exc:
            print(f"{path}: {exc}")
    with open(args.texts, encoding="utf-8") as f:
        pieces, lines = [], [x.strip() for x in f if x.strip()]
    rng.shuffle(lines)
    for line in lines:
        if rng.random() < 0.15:  # some that stop anywhere
            line = line[: rng.randrange(4, 1 + max(5, len(line) // 2))]
        pieces += text.segments(line)
        if len(pieces) >= args.count:
            break
    jobs = []
    for piece in pieces[: args.count]:  # three of four are zero-shot requests, the rest have no speech prompt
        (transcript, speech), kind = rng.choice(voices), rng.random()
        head = SYSTEM + END_OF_PROMPT
        if kind < 0.75:
            head += transcript
        elif kind < 0.9:
            head = f"{SYSTEM} {rng.choice(INSTRUCTIONS)}{END_OF_PROMPT}"
        jobs.append((text.encode(head), text.encode(piece), speech if kind < 0.75 else []))
    jobs = sorted((j for j in jobs if sum(map(len, j)) < 900), key=lambda j: len(j[1]))
    batches = [jobs[i : i + 64] for i in range(0, len(jobs), 64)]
    rng.shuffle(batches)
    lm, out, start = SpeechLM(load(f"{args.model}/llm.pt"), slots=64, max_tokens=1536, max_new=1024), [], time.time()
    for i, batch in enumerate(batches):
        made = lm.generate(
            [(head + ids, speech) for head, ids, speech in batch],
            [2 * len(ids) for _, ids, _ in batch],
            [min(20 * len(ids), 600) for _, ids, _ in batch],
            [rng.getrandbits(62) for _ in batch],
            steps=8,
        )
        for (head, ids, speech), tokens in zip(batch, made):
            out.append((np.array(head + ids, np.int32), np.array(speech, np.int16), tokens.astype(np.int16)))
        if i % 50 == 0:
            rate = sum(len(o[2]) for o in out) / (time.time() - start)
            print(f"batch {i} of {len(batches)}, {rate:.0f} tokens/s", flush=True)
    torch.save(out, args.out)
    print(f"{len(out)} sequences, {sum(len(o[2]) for o in out) / 1e6:.2f} million tokens")


# ---- features ------------------------------------------------------------------------------------
# Per generated token: state that led to it, its law, itself, tokens before and after it.
FIELDS = {
    "state": (np.float16, (len(LAYERS_SEEN), DIM)),
    "p": (np.float16, (TOP,)),
    "id": (np.int16, (TOP,)),
    "token": (np.int16, ()),
    "index": (np.int32, ()),
    "left": (np.int32, ()),
}


def features(args) -> None:
    sequences = [s for s in torch.load(args.corpus, weights_only=False) if len(s[2]) > 8]

    def size(s):
        return sum(map(len, s)) + 2

    sequences.sort(key=size)
    total, teacher = sum(len(s[2]) for s in sequences), Teacher(args.model, torch.bfloat16)
    os.makedirs(args.out, exist_ok=True)
    out = {
        k: np.lib.format.open_memmap(f"{args.out}/{k}.npy", "w+", kind, (total, *shape))
        for k, (kind, shape) in FIELDS.items()
    }
    i = done = 0
    while i < len(sequences):
        n = 1
        while i + n < len(sequences) and (n + 1) * size(sequences[i + n]) < 60000:
            n += 1
        batch, i = sequences[i : i + n], i + n
        width = max(map(size, batch))
        x, at = torch.zeros(n, width, DIM, device="cuda", dtype=torch.bfloat16), []
        for row, (ids, prompt, made) in enumerate(batch):
            e = teacher.embed(ids, np.concatenate([prompt, made]))
            x[row, : len(e)] = e
            first = row * width + len(ids) + 1 + len(prompt)
            at.append(torch.arange(first, first + len(made)))
        state = teacher.states(x, torch.cat(at).cuda(), LAYERS_SEEN)
        law = [F.linear(h, teacher.head[:CODES]).softmax(-1).topk(TOP, -1) for h in state[:, -1].split(16384)]
        lengths = [len(s[2]) for s in batch]
        part = {
            "state": state.half(),
            "p": torch.cat([q.values for q in law]).half(),
            "id": torch.cat([q.indices for q in law]).short(),
        }
        part = {k: v.cpu().numpy() for k, v in part.items()} | {
            "token": np.concatenate([s[2] for s in batch]),
            "index": np.concatenate([np.arange(m) for m in lengths]),
            "left": np.concatenate([m - 1 - np.arange(m) for m in lengths]),
        }
        for k, v in part.items():
            out[k][done : done + len(v)] = v
        done += sum(lengths)
    print(f"{args.out}: {len(sequences)} sequences, {total / 1e6:.2f} million tokens")


# ---- training ------------------------------------------------------------------------------------
class Draft(nn.Module):
    def __init__(self, model: str):
        super().__init__()
        sd = load(f"{model}/llm.pt")
        self.scale = nn.Parameter(torch.tensor(0.3))
        self.emb = nn.Embedding(CODES, DIM)
        self.head = nn.Linear(DIM, CODES, bias=False)
        self.fuse = nn.Linear(len(LAYERS_SEEN) * DIM, DIM, bias=False)
        self.gate = nn.Linear(DIM, FFN, bias=False)
        self.up = nn.Linear(DIM, FFN, bias=False)
        self.down = nn.Linear(FFN, DIM, bias=False)
        with torch.no_grad():  # starts as a copy of the language model's own embedding and head
            self.emb.weight.copy_(F.rms_norm(sd["speech_embedding.weight"][:CODES].float(), (DIM,)))
            self.head.weight.copy_(sd["llm_decoder.weight"][:CODES].float() * sd["llm.model.model.norm.weight"].float())
            self.fuse.weight.zero_()[:, -DIM:].copy_(torch.eye(DIM))
            self.down.weight.zero_()

    @torch.autocast("cuda", torch.bfloat16)
    def forward(self, state: torch.Tensor, tokens: torch.Tensor) -> torch.Tensor:
        """state [B, 3, D], tokens [B, K]: the token of that position and those after it -> logits of the K tokens that
        follow them"""
        x, out = rms(self.fuse(state.flatten(1)).float()), []
        for j in range(tokens.shape[1]):
            y = rms(x) + self.scale * self.emb(tokens[:, j])
            z = rms(y)
            x = y + self.down(F.silu(self.gate(z)) * self.up(z)).float()
            out.append(self.head(rms(x)).float())
        return torch.stack(out, 1)

    def weights(self) -> dict[str, torch.Tensor]:
        """As SpeechLM expects them."""
        w = dict(
            emb=self.scale * self.emb.weight,
            gate=self.gate.weight,
            up=self.up.weight,
            down=self.down.weight,
            head=self.head.weight,
            fuse=self.fuse.weight,
        )
        return {k: v.detach().half().cpu() for k, v in w.items()} | {"taps": torch.tensor(LAYERS_SEEN)}


class Data:
    """Random batches from memory-mapped arrays, prepared by threads."""

    def __init__(self, path: str):
        self.f = {k: np.load(f"{path}/{k}.npy", mmap_mode="r") for k in FIELDS}
        self.size = len(self.f["token"])

    def valid(self, index: np.ndarray) -> np.ndarray:
        return np.sort(index[self.f["left"][index] >= GUESSES])

    def get(self, index: np.ndarray) -> tuple[torch.Tensor, ...]:
        """state [B, 3, D], tokens [B, K], the ten tokens before each guess [B, K, 10], laws of the guesses p, id [B, K,
        TOP]"""
        at = index[:, None] + np.arange(1, GUESSES + 1)
        before = at[..., None] - np.arange(1, 11)
        exists = self.f["index"][index][:, None, None] + np.arange(1, GUESSES + 1)[None, :, None] >= np.arange(1, 11)

        def gpu(x):
            return torch.from_numpy(x).pin_memory().cuda(non_blocking=True)

        return (
            gpu(self.f["state"][index]).float(),
            gpu(self.f["token"][at - 1].astype(np.int64)),
            gpu(np.where(exists, self.f["token"][np.maximum(before, 0)], -1).astype(np.int64)),
            gpu(self.f["p"][at]).float(),
            gpu(self.f["id"][at].astype(np.int64)),
        )

    def stream(self, batch: int, threads: int = 8):
        ready: queue.Queue = queue.Queue(24)

        def work(seed: int) -> None:
            rng = np.random.default_rng(seed)
            while True:
                ready.put(self.get(self.valid(rng.integers(0, self.size - GUESSES, int(batch * 1.03)))[:batch]))

        for t in range(threads):
            threading.Thread(target=work, args=(t,), daemon=True).start()
        while True:
            yield ready.get()


def nucleus(p: torch.Tensor, top_p: float = 0.8, top_k: int = 25) -> torch.Tensor:
    """p sorted in descending order"""
    return p * ((p.cumsum(-1) - p < top_p) & (torch.arange(p.shape[-1], device=p.device) < top_k))


def draw(p, ids, top_p, recent, noise, noise2) -> torch.Tensor:
    """The sampler of the engine: a race within the nucleus; if a token of the recent past wins, a second race between
    all others."""

    def race(q, e):
        times = torch.where(q > 0, e.gather(-1, ids) / q.clamp_min(1e-30), torch.inf)
        return ids.gather(-1, times.argmin(-1, keepdim=True))

    first = race(nucleus(p, top_p), noise)
    second = race(torch.where(ids == first, 0.0, p), noise2)
    return torch.where((recent == first).any(-1, keepdim=True), second, first)[..., 0]


@torch.no_grad()
def evaluate(net: Draft, data: Data, top_p: float = 0.95, count: int = 24000) -> str:
    index = data.valid(np.linspace(0, data.size - GUESSES - 1, count).astype(np.int64))
    g = torch.Generator("cuda").manual_seed(1)
    hits = torch.zeros(GUESSES, device="cuda")
    alive = torch.zeros(GUESSES, device="cuda")
    for part in np.array_split(index, max(1, len(index) // 3000)):
        state, tokens, recent, p, ids = data.get(part)
        logits, ok = net(state, tokens), torch.ones(len(part), dtype=torch.bool, device="cuda")
        for j in range(GUESSES):
            noise = [torch.empty(len(part), CODES, device="cuda").exponential_(generator=g) for _ in range(2)]
            q, candidates = logits[:, j].softmax(-1).topk(256, -1)
            picked = draw(p[:, j], ids[:, j], 0.8, recent[:, j], *noise)
            same = picked == draw(q, candidates, top_p, recent[:, j], *noise)
            ok &= same
            hits[j] += same.sum()
            alive[j] += ok.sum()
    n = len(index)
    right = ", ".join(f"{100 * h / n:.1f} %" for h in hits.tolist())
    return f"right guesses {right}; tokens per pass {1 + alive.sum().item() / n:.3f}"


def train(args) -> None:
    torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32 = True
    data, dev, net = Data(args.train), Data(args.dev), Draft(args.model).cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, betas=(0.9, 0.98), weight_decay=0.01, fused=True)
    # A guess only counts if those before it were right.
    importance = torch.tensor([1, 0.8, 0.6, 0.5, 0.4], device="cuda")
    batches, start = data.stream(4096), time.time()
    for step in range(args.steps):
        if step % max(1, args.steps // 4) == 0:
            print(f"step {step}, {time.time() - start:.0f} s: {evaluate(net, dev)}", flush=True)
        for group in opt.param_groups:
            group["lr"] = 1e-3 * min(1, step / 200) * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * step / args.steps)))
        state, tokens, _, p, ids = next(batches)
        target = nucleus(p)
        target = target / target.sum(-1, keepdim=True)
        likelihood = (target * net(state, tokens).log_softmax(-1).gather(-1, ids)).sum(-1)
        loss = -(likelihood * importance).mean() / importance.mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
    print(f"development set: {evaluate(net, dev)}\ntraining set: {evaluate(net, data)}")
    torch.save(net.weights(), args.out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    for command, names in (
        ("corpus", ("model", "voices", "texts", "out")),
        ("features", ("model", "corpus", "out")),
        ("train", ("model", "train", "dev", "out")),
    ):
        p = sub.add_parser(command)
        for name in names:
            p.add_argument(name)
        p.add_argument("--count", type=int, default=50000)
        p.add_argument("--seed", type=int, default=0)
        p.add_argument("--steps", type=int, default=14000)
    args = ap.parse_args()
    globals()[args.command](args)
