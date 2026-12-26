"""Vocoder against upstream's module in the same process (fp32, TF32 off).  Limits: docs/ACCEPTANCE.md."""

import pytest
import torch

from cv3.vocoder import Vocoder

from . import upstream

LIMIT = 60.0


@pytest.fixture(scope="module")
def voc(weights, noise):
    return Vocoder(weights("hift"), noise[1])


@pytest.fixture(scope="module")
def items(golden, reference):
    out = []
    for name, c in golden["cases"].items():
        for mel, stock in c["hift"]:
            mel = mel[0].T.cuda()
            out.append((name, mel, upstream.wave(reference["hift"], mel), stock[0].cuda()))
    return out


def snr(ref, x):
    return 10 * torch.log10(ref.square().sum() / (x - ref).square().sum()).item()


def test_noise_is_upstreams(golden, noise, reference):
    assert torch.equal(noise[1], reference["hift"].m_source.l_sin_gen.sine_waves[0].cpu())
    n = golden["sine_noise"].reshape(-1, 9)
    assert torch.equal(noise[1][: len(n)], n)  # also what the stock environment draws


@pytest.mark.parametrize("graph", [False, True])
def test_waveform_matches_upstream(voc, items, graph):
    for name, mel, ref, stock in items:
        out, n = voc([mel], graph=graph)
        assert n[0] == len(ref)
        db = snr(ref, out[0, : n[0]])
        print(
            f"{name:9s} {len(mel):4d} frames, graph={graph}: engine {db:.1f} dB, "
            f"upstream in its stock environment {snr(ref, stock):.1f} dB"
        )
        assert db >= LIMIT


@pytest.mark.parametrize("graph", [False, True])
def test_padded_batches_match_upstream(voc, items, reference, graph):
    work = [(name, mel, ref) for name, mel, ref, _ in items]
    for i, (name, mel, _, _) in enumerate(items):  # short ones, for a large batch
        mel = mel[20 : 110 + 5 * i]
        work.append((name, mel, upstream.wave(reference["hift"], mel)))
    groups = voc.batches([len(mel) for _, mel, _ in work])
    assert sorted(i for g in groups for i in g) == list(range(len(work))) and {len(g) for g in groups} >= {2, 8}
    for group in groups:
        out, n = voc([work[i][1] for i in group], graph=graph)
        for row, i in enumerate(group):
            name, _, ref = work[i]
            db = snr(ref, out[row, : n[row]])
            print(f"{name:9s} batch of {len(group)}, graph={graph}: {db:.1f} dB")
            assert n[row] == len(ref) and db >= LIMIT


@pytest.mark.parametrize("graph", [False, True])
def test_results_are_reproducible(voc, items, graph):
    mels = [mel for _, mel, _, _ in items]
    for group in voc.batches([len(m) for m in mels]):
        first, *others = (voc([mels[i] for i in group], graph=graph)[0] for _ in range(5))
        assert all(torch.equal(x, first) for x in others)


def test_long_sequences_need_no_graph(voc, items, reference):
    graphs, mels = len(voc._graphs), torch.cat([mel for _, mel, _, _ in items])
    for frames in (voc.BUDGET + 100, voc.MAX_FRAMES):
        ref = upstream.wave(reference["hift"], mels[:frames])
        out, (n,) = voc([mels[:frames]])
        db = snr(ref, out[0, :n])
        print(f"{frames} frames, without a graph: {db:.1f} dB")
        assert n == len(ref) and db >= LIMIT
    assert len(voc._graphs) == graphs


def test_long_sequences_share_their_memory(voc):
    """Each one is longer than those before it, so nothing of theirs could be used again if the sizes were different."""
    torch.cuda.empty_cache()
    before, grown = torch.cuda.memory_reserved(), []
    for frames in range(voc.BUDGET + 100, voc.MAX_FRAMES, 300):
        voc([torch.full((frames, 80), -6.0, device="cuda")])
        grown.append((torch.cuda.memory_reserved() - before) / 2**30)
    print("GiB more after each long sequence:", " ".join(f"{g:.2f}" for g in grown))
    assert grown[-1] < grown[0] + 0.1


def test_impossible_batches_are_rejected(voc):
    assert not any(voc.fits(f) for f in ([], [0], [voc.MAX_FRAMES + 1], [2000] * 5, [10] * 17))
    with pytest.raises(ValueError):
        voc([torch.zeros(voc.MAX_FRAMES + 1, 80).cuda()])
