"""What the language model says: corpus.py MODEL_DIR TEXTS VOICES.pt SPLIT OUT.pt [--count N]

TEXTS has one text per line, in Chinese, English or both.  They pass through the engine's front end, which divides them
into sentences.  Every sentence gets a voice of SPLIT, 15 % of them a fusion of several.  The tokens are drawn exactly
as upstream does it, 15 % with the rules of its master branch, from the model in fp16.  Makes some 10,000 tokens per
second and needs 20 GB of GPU memory.
"""

from __future__ import annotations

import argparse
import random
import time
from collections import deque

import teacher
import torch
import torch.nn.functional as F
from teacher import HEADS, LAYERS, STOP, D, Teacher, V, first_place, noise

from itts import cuda
from itts.text import TextFrontEnd

USUAL = 9  # tokens of speech for one of the text; mostly there are fewer
MORE = 64  # positions by which the caches grow for sentences that become longer


@torch.inference_mode()
def speak(model: Teacher, batch: list[dict], voices: dict[str, torch.Tensor]) -> list[list[int]]:
    """The tokens of all sentences, each with its end unless it reached the greatest length"""
    prompts, B = model.prompts(batch, voices), len(batch)
    lengths = torch.tensor([len(p) for p in prompts], device="cuda")
    T, limit = int(lengths.max()), torch.minimum(804 - lengths, torch.tensor(768, device="cuda"))
    steps = int(limit.max())
    x = torch.zeros(B, T, D, device="cuda", dtype=model.dtype)
    there = torch.zeros(B, T + steps, dtype=torch.bool, device="cuda")  # prompts end at the same position
    seen = torch.zeros(B, V, dtype=torch.bool, device="cuda")
    for b, (p, s) in enumerate(zip(prompts, batch)):
        x[b, T - len(p) :], there[b, T - len(p) :] = p, True
        seen[b, : 1 if s["master"] else len(p)] = True
    room = T + min(steps, USUAL * max(len(s["ids"]) for s in batch))
    cache = [torch.empty(2, B, HEADS, room, D // HEADS, device="cuda", dtype=model.dtype) for _ in range(LAYERS)]
    causal = torch.ones(T, T, dtype=torch.bool, device="cuda").tril() & there[:, None, None, :T]
    # a position in front of the prompt sees at least itself
    mask = causal | torch.eye(T, dtype=torch.bool, device="cuda")
    first = torch.tensor([first_place(s["master"]) for s in batch], device="cuda")
    seeds = torch.tensor([s["seed"] for s in batch], device="cuda")
    drawn, ends = torch.zeros(B, steps, dtype=torch.long, device="cuda"), limit.clone()
    alive = torch.arange(B, device="cuda")
    for n in range(steps):
        x = deque(model.layers(x, cache, T + n - 1 if n else 0, mask), 1).pop()  # what the last layer hands on
        p, ids = teacher.law(model.head(model.norms(x[:, -1])), seen)
        token = ids.gather(1, (p / noise(seeds[:, None], n, ids)).argmax(-1, keepdim=True))[:, 0]
        drawn[alive, n] = token
        seen.scatter_(1, token[:, None], True)
        ends[alive[token == STOP]] = n + 1
        more = MORE if T + n == room else 0  # positions that the caches lack
        if more or n % 16 == 15 or n + 1 == steps:  # now and then, those that are complete leave
            on = (ends[alive] > n + 1).nonzero()[:, 0]
            if not len(on):
                break
            if more or len(on) < 0.8 * len(alive):
                room += more
                for i in range(LAYERS):
                    cache[i] = cache[i][:, on]
                    if more:
                        cache[i] = F.pad(cache[i], (0, 0, 0, more))
                alive, seen, there, seeds, token, first = (z[on] for z in (alive, seen, there, seeds, token, first))
        x = (
            model.w["mel_embedding.weight"][token]
            + model.w["mel_pos_embedding.emb.weight"][(first + n).clamp_max(teacher.PLACES - 1)]
        )[:, None]
        mask = there[:, None, None, : T + n + 1]
    return [row[:end].tolist() for row, end in zip(drawn.cpu(), ends.tolist())]


def main(args) -> None:
    rng, voices = random.Random(args.seed), {args.split: torch.load(args.voices, weights_only=True)[args.split]}
    front_end, data = TextFrontEnd(f"{args.model_dir}/bpe.model", cuda.cache_dir() / "grammars"), []
    with open(args.texts, encoding="utf-8") as f:
        texts = [line.strip() for line in f if line.strip()]
    rng.shuffle(texts)
    for text in texts:
        for ids in front_end(text):
            if len(ids) < 3:
                continue
            fused = 1 if rng.random() < 0.85 else rng.choice((2, 2, 3, 4, 5))
            data.append(
                dict(
                    ids=[int(i) for i in ids],
                    voices=[rng.randrange(len(voices[args.split])) for _ in range(fused)],
                    split=args.split,
                    seed=rng.getrandbits(62)
                    if rng.random() < 0.9
                    else 8,  # 8: what upstream takes if a request names none
                    master=rng.random() < 0.15,
                )
            )
        if args.count and len(data) >= args.count:
            break
    model = Teacher(args.model_dir, torch.float16)
    data.sort(key=lambda s: len(s["ids"]))
    groups = [[]]
    for s in data:  # the last one of a group is its longest
        room = args.tokens // (35 + (1 + USUAL) * len(s["ids"]))
        if groups[-1] and len(groups[-1]) >= min(384, room):
            groups.append([])
        groups[-1].append(s)
    start, made = time.time(), 0
    for i, group in enumerate(groups):
        for s, tokens in zip(group, speak(model, group, voices)):
            s["tokens"] = tokens
            made += len(tokens)
        if i % 10 == 0:
            print(
                f"{i + 1} of {len(groups)} batches, {made:,} tokens, {made / (time.time() - start):,.0f} per second",
                flush=True,
            )
    torch.save(data, args.out)
    endless = sum(s["tokens"][-1] != STOP for s in data)
    print(f"{len(data)} sentences, {made:,} tokens; {endless} without an end")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("model_dir", "texts", "voices", "split", "out"):
        ap.add_argument(name)
    ap.add_argument("--count", type=int, help="stop after so many sentences")
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--tokens", type=int, default=130_000, help="positions of a batch, 123 KB each")
    main(ap.parse_args())
