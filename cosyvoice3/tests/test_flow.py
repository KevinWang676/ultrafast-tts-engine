"""Flow stage against upstream's module in the same process (fp32, TF32 off).  Limits: docs/ACCEPTANCE.md."""

import pytest
import torch
import torch.nn.functional as F

from cv3.flow import FlowDecoder

from . import upstream

LIMIT = 2e-3


@pytest.fixture(scope="module")
def flow(weights, noise):
    return FlowDecoder(weights("flow"), noise[0])


@pytest.fixture(scope="module")
def items(golden, reference):
    """(name, inputs, upstream fp32, upstream fp16, stock environment)"""
    out = []
    for name, c in golden["cases"].items():
        for k, stock in c["flow"]:
            it = (
                torch.cat([k["prompt_token"], k["token"]], 1)[0].long().cuda(),
                k["prompt_feat"][0].cuda(),
                k["embedding"][0].cuda(),
            )
            out.append(
                (
                    name,
                    it,
                    upstream.mel(reference["flow"], *it),
                    upstream.mel(reference["flow"], *it, autocast=True),
                    stock[0].T.cuda(),
                )
            )
    return out


def rel(ref, x):
    return ((x - ref).norm() / ref.norm()).item()


def test_noise_is_upstreams(golden, noise, reference):
    assert torch.equal(noise[0], reference["flow"].decoder.rand_noise.cpu())
    assert torch.equal(noise[0], golden["rand_noise"])


def test_mel_matches_upstream(flow, items):
    for name, it, ref, half, stock in items:
        out = flow.solve([it])[0]
        assert out.shape == ref.shape
        e, own = rel(ref, out), rel(ref, half)
        print(
            f"{name:9s} {len(ref):4d} frames: engine {e:.2e}, upstream fp16 {own:.2e}, "
            f"upstream in its stock environment {rel(ref, stock):.2e}"
        )
        assert e <= LIMIT and e < own


def test_packed_batches_match_upstream(flow, items):
    groups, cur = [], []
    for it in items:  # as many as fit into one packed batch
        if not flow.fits([len(i[1][0]) * 2 for i in cur + [it]]):
            groups.append(cur)
            cur = []
        cur.append(it)
    for group in groups + [cur]:
        for (name, _, ref, half, _), out in zip(group, flow.solve([i[1] for i in group])):
            e = rel(ref, out)
            print(f"{name:9s} in a batch of {len(group)}: {e:.2e}")
            assert e <= LIMIT and e < rel(ref, half)


def test_oversized_batches_are_rejected(flow, items):
    assert not flow.fits([]) and not flow.fits([flow.MAX_TOKENS // 2 + 1]) and not flow.fits([10] * 40)
    with pytest.raises(ValueError):
        flow.solve([i[1] for i in items] * 4)


def test_few_convolutions_have_to_be_planned(flow, items, monkeypatch):
    """That takes the CPU 1 ms for every new size, and all plans are kept."""
    sizes, conv1d, (tokens, mel, speaker) = set(), F.conv1d, items[0][1]
    monkeypatch.setattr(F, "conv1d", lambda x, *a: sizes.add(x.shape) or conv1d(x, *a))
    for count in range(1, 9):
        for n in range(48, 500, 11):
            if flow.fits([2 * n] * count):
                flow._load([(tokens.repeat(500 // len(tokens) + 1)[: n - i], mel[:40], speaker) for i in range(count)])
    assert len(sizes) == 2 * 2 * 4  # layers, lengths up to 512, sequences up to 8


def test_a_completely_full_batch(flow, items, reference):
    """The last sequence ends where the buffers end."""
    tokens, mel, speaker = items[0][1]
    batch = [(tokens.repeat(2512 // len(tokens) + 1)[:2512], mel, speaker), (tokens[:48], mel[:40], speaker)]
    assert flow.tokens([2 * len(i[0]) for i in batch]) == flow.MAX_TOKENS
    for it, out in zip(batch, flow.solve(batch)):
        ref, half = (upstream.mel(reference["flow"], *it, autocast=fp16) for fp16 in (False, True))
        e, own = rel(ref, out), rel(ref, half)
        print(f"{len(ref):4d} frames in a full batch: engine {e:.2e}, upstream fp16 {own:.2e}")
        assert out.shape == ref.shape and e <= LIMIT and e < own
