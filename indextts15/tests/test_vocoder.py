"""The vocoder against exact arithmetic, with upstream's latent vectors"""

import statistics

import pytest
import torch

from . import reference
from .conftest import level


@pytest.fixture(scope="module")
def vocoder(checkpoint):
    from itts.vocoder import Vocoder

    with torch.inference_mode():
        v = Vocoder(checkpoint[1], tokens=1024, places=16)
        yield v


@pytest.fixture(scope="module")
def sentences(golden):
    """(latent vectors, speaker, upstream's samples) of one sentence of every request"""
    out = []
    for job in golden:
        speaker = sum(s.reshape(512) for s in job["speaker"][: len(job["refs"])]) / len(job["refs"])
        out.append((job["latent"][-1].reshape(-1, 1280).cuda(), speaker.cuda(), job["wave"][-1].reshape(-1).cuda()))
    return out


def run(vocoder, sentences) -> list[torch.Tensor]:
    voices = [vocoder.voice(s[1]) for s in sentences]
    torch.cuda.synchronize()
    ends = vocoder([s[0] for s in sentences], voices)
    vocoder.stream.synchronize()
    out = [vocoder.wave[a:b].clone() for a, b in zip(ends, ends[1:])]
    pcm = [vocoder.pcm[a:b].clone() for a, b in zip(ends, ends[1:])]
    torch.cuda.synchronize()
    for x, y in zip(out, pcm):
        assert torch.equal((32767 * x).clamp(-32767, 32767).to(torch.int16), y)
    return out


@torch.inference_mode()
def test_against_exact_arithmetic(vocoder, checkpoint, sentences, monkeypatch):
    """How large the errors are depends on how much a sentence amplifies them.  A single one proves nothing: with latent
    vectors that are off by a millionth, the error of either can be several dB larger or smaller"""
    monkeypatch.setattr(torch.backends.cudnn, "allow_tf32", False)
    weights, ours, theirs = reference.vocoder_weights(checkpoint[1]), [], []
    for s in sentences:
        exact = reference.vocode(*s[:2], weights)
        ours.append(level(run(vocoder, [s])[0], exact))
        theirs.append(level(s[2], exact))
    for who, errors in (("engine", ours), ("upstream", theirs)):
        middle, worst = statistics.median(errors), max(errors)
        print(f"{len(errors)} sentences, {who}: median {middle:.1f} dB, from {min(errors):.1f} to {worst:.1f} dB")
    print(f"the engine is closer in {sum(a < b for a, b in zip(ours, theirs))}")
    assert statistics.mean(ours) < min(-50, statistics.mean(theirs)) and max(ours) < max(theirs)


@torch.inference_mode()
def test_sentences_do_not_influence_each_other(vocoder, sentences):
    pick = sorted(sentences, key=lambda s: len(s[0]))[:6]
    alone = [run(vocoder, [s])[0] for s in pick]
    for a, b in zip(alone, run(vocoder, pick)):
        assert torch.equal(a, b)


@torch.inference_mode()
def test_the_shortest_and_the_longest_sentence(vocoder, sentences):
    s = max(sentences, key=lambda s: len(s[0]))
    long = s[0].repeat(8, 1)[: vocoder.tokens]
    whole = run(vocoder, [(long, s[1])])[0]
    assert len(whole) == 1024 * len(long) and whole.isfinite().all()
    assert len(run(vocoder, [(long[:1], s[1])])[0]) == 1024


@torch.inference_mode()
@pytest.mark.parametrize("lengths", [(1,), (9,), (64,), (257,), (1024,), (5, 300), (1,) * 16, (7, 9, 200, 1, 33)])
def test_what_the_memory_held_before_does_not_matter(vocoder, sentences, lengths):
    """The kernels read a little more than they use, and all lengths share the same memory"""
    s = max(sentences, key=lambda s: len(s[0]))
    long = s[0].repeat(8, 1)
    results = []
    for byte in (0, 0xFF):  # zeros, NaN
        vocoder._arena.fill_(byte)
        vocoder.wave.view(torch.uint8).fill_(byte)
        results.append(run(vocoder, [(long[:n], s[1]) for n in lengths]))
    for a, b in zip(*results):
        assert a.isfinite().all() and torch.equal(a, b)
