"""The training scripts: the language model for many sentences at a time, the draft network's data, and the rounding of
weights"""

import sys

import pytest
import torch

from . import reference
from .conftest import MODEL, ROOT

sys.path.insert(0, str(ROOT / "training"))


@pytest.fixture(scope="module")
def data(sentences):
    """Upstream's sentences in the form of a corpus, and their voices"""
    some = sentences[:12]
    voices = {"upstream": torch.stack([s.conditions for s in some]).cpu()}
    return [
        dict(ids=s.ids, voices=[i], split="upstream", seed=s.seed, master=False, tokens=s.tokens)
        for i, s in enumerate(some)
    ], voices


@torch.inference_mode()
def test_many_sentences_at_a_time(checkpoint, sentences, data):
    """The laws that the draft network learns are those of the plain model"""
    from draft import observe
    from teacher import Teacher

    z, plain = observe(Teacher(MODEL), *data), reference.GPT(checkpoint[0])
    for b, s in enumerate(sentences[:12]):
        prompt, n = plain.prompt(s.conditions, s.ids), len(s.tokens)
        x = torch.cat([prompt, plain.speech(s.tokens[:-1], list(range(2, n + 1)))])
        logits = plain.logits(plain.run(x)[len(prompt) - 1 :])
        seen = reference.seen(s.tokens, list(range(len(prompt))))
        law = reference.draw(logits, seen, s.seed, dtype=torch.float32)[1]
        distance = (torch.zeros_like(law).scatter_(-1, z.ids[b, :n], z.p[b, :n]) - law).abs().sum(-1) / 2
        assert distance.max() < 1e-4 and z.n[b] == n


@torch.inference_mode()
def test_the_corpus_is_what_upstream_says(data):
    """The same tokens until rounding decides about one of them"""
    from corpus import speak
    from teacher import Teacher

    common = parted = 0
    for ours, s in zip(speak(Teacher(MODEL, torch.float16), *data), data[0]):
        theirs = s["tokens"]
        same = next((i for i, (a, b) in enumerate(zip(ours, theirs)) if a != b), min(len(ours), len(theirs)))
        common, parted = common + same, parted + (ours != theirs)
    print(f"{common} tokens in common, {parted} of {len(data[0])} sentences part")
    assert parted < 0.015 * common


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("bits", [4, 8])
def test_errors_make_up_for_each_other(bits):
    from teacher import gptq, values

    g = torch.Generator("cuda").manual_seed(0)
    x = torch.randn(20_000, 256, device="cuda", generator=g) @ (
        torch.randn(256, 256, device="cuda", generator=g) * torch.logspace(0, -2, 256, device="cuda")
    )
    w, most = torch.randn(128, 256, device="cuda", generator=g), 2 ** (bits - 1) - 1
    codes, scales = gptq(w, x.T @ x / len(x), bits, 0.003)
    assert codes.min() >= 1 and codes.max() <= 2 * most + 1 and scales.dtype == torch.half
    s = (w.unflatten(1, (4, 64)).abs().amax(-1) / most).half().float()[..., None]
    nearest = ((w.unflatten(1, (4, 64)) / s).round() * s).flatten(1)
    ours, plain = (((v - w) @ x.T).square().mean().item() for v in (values(codes, scales, bits), nearest))
    print(f"{bits} bits: error {ours / plain:.2f} of that of the nearest integers")
    assert ours < 0.5 * plain
