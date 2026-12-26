import os

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from cv3.lm import CODES, DIM, FFN, SpeechLM, consistently_faster, matrices, rounded_up, step_sizes

from .conftest import ASSETS


def draft_network(weights) -> dict[str, torch.Tensor]:
    """The trained draft network, or a crude one made of the language model's own embeddings and head."""
    if os.path.exists(f"{ASSETS}/draft.pt"):
        return torch.load(f"{ASSETS}/draft.pt", map_location="cpu", weights_only=True)
    sd = weights("llm")
    zero = torch.zeros(FFN, DIM)
    return dict(
        taps=torch.tensor([8, 16, 24]),
        fuse=torch.cat([torch.zeros(DIM, 2 * DIM), torch.eye(DIM)], 1),
        gate=zero,
        up=zero,
        down=zero.T,
        emb=0.3 * F.rms_norm(sd["speech_embedding.weight"][:CODES].float(), (DIM,)),
        head=sd["llm_decoder.weight"][:CODES].float() * sd["llm.model.model.norm.weight"].float(),
    )


def rounding_file() -> dict[str, torch.Tensor] | None:
    path = f"{ASSETS}/rounding.pt"
    return torch.load(path, map_location="cpu", weights_only=True) if os.path.exists(path) else None


@pytest.fixture(scope="module")
def lm(golden, weights):
    return SpeechLM(weights("llm"), draft_network(weights), rounding_file())


def prompt_of(rec):
    return torch.cat([rec["prompt_text"], rec["text"]], 1)[0].tolist(), rec["prompt_speech_token"][0].tolist()


@pytest.mark.parametrize("nearest,limit", [(False, 1.5e-5), (True, 5e-5)])
def test_teacher_forced_logits(lm, golden, weights, nearest, limit):
    """KL divergence from upstream in fp32.  With bf16, which upstream uses with vLLM, it is 3.7e-4 to 1.0e-3."""
    if nearest:
        lm = SpeechLM(weights("llm"), slots=1)
    elif rounding_file() is None:
        pytest.skip("no rounding.pt")
    for name, c in golden["cases"].items():
        rec, toks = c["llm"][0]
        emb = torch.cat(
            [torch.from_numpy(lm.prompt_embedding(*prompt_of(rec))), lm.speech_emb[torch.tensor(toks)]]
        ).numpy()
        ref = c["tf_logits"].cuda()
        out = lm.score(emb)[c["tf_start"] :].cpu().cuda()
        lp, lq = ref.log_softmax(-1), out.log_softmax(-1)
        kl = (lp.exp() * (lp - lq)).sum(-1)
        top = (ref.argmax(-1) == out.argmax(-1)).float().mean().item()
        print(f"{name}: steps={len(ref)} KL mean={kl.mean():.2e} max={kl.max():.2e} argmax agree={top:.4f}")
        assert kl.mean() < limit


def test_rounding_fits_the_model(weights):
    """The file chooses between the two integers next to every weight, and is not used for other weights."""
    rounding, changed = rounding_file(), []
    if rounding is None:
        pytest.skip("no rounding.pt")
    for name, layer, w in matrices(weights("llm")):
        w = w.cuda()
        x, up = w.reshape(len(w), -1, 64) / step_sizes(w, 10), rounded_up(rounding, name, layer, w)
        changed.append((x.floor() + up.reshape(x.shape) != x.round()).float().mean().item())
        assert 0.02 < changed[-1] < 0.45, (name, layer)  # 0.5 if the choice had nothing to do with the weights
        w[0, 0] += 1e-3
        assert rounded_up(rounding, name, layer, w) is None
    print(f"{np.mean(changed):.1%} of the weights do not take the nearest integer, in one matrix {max(changed):.1%}")


def test_rounding_for_another_model_is_ignored(weights, caplog):
    rounding = rounding_file()
    if rounding is None:
        pytest.skip("no rounding.pt")
    rounding["down_sum"] = rounding["down_sum"] * 1.001
    SpeechLM(weights("llm"), rounding=rounding, slots=1)
    assert "24 of 97 matrices" in caplog.text


@pytest.mark.parametrize("additions", [0, 3000])
def test_scoring_is_ordered_with_the_stream_of_the_caller(lm, additions):
    """Whether that one is idle or far behind."""
    emb, other = (lm.prompt_embedding(list(range(k, k + 200)), []) for k in (100, 300))
    expected, work = lm.score(emb), torch.zeros(1 << 23, device="cuda")
    torch.cuda.synchronize()
    lm.score(other)  # leaves other numbers in the memory of the next result
    for _ in range(additions):
        work += 1
    assert (lm.score(emb) == expected).all() and expected.abs().max() > 1


def jobs(golden, count):
    cs = [c["llm"][0][0] for c in golden["cases"].values()]
    cs = [cs[i % len(cs)] for i in range(count)]
    n = [c["text"].shape[1] for c in cs]
    return [prompt_of(c) for c in cs], [2 * k for k in n], [min(20 * k, 700) for k in n], list(range(11, 11 + count))


def same(a, b) -> bool:
    return len(a) == len(b) and all(len(x) == len(y) and (x == y).all() for x, y in zip(a, b))


@pytest.fixture(scope="module")
def plain(lm, golden):
    """32 sequences, made without guesses"""
    return lm.generate(*jobs(golden, 32), guesses=0)


def test_generation_is_batch_invariant(lm, golden, plain):
    work = jobs(golden, 8)
    for i, b in enumerate(plain[:8]):
        alone = lm.generate(*(w[i : i + 1] for w in work), guesses=0)
        assert (b < CODES).all() and work[1][i] <= len(b) <= work[2][i]
        assert same(alone, [b])  # bitwise independent of batch composition


# All layouts that the engine uses, and some others
@pytest.mark.parametrize(
    "sequences,guesses", sorted({*SpeechLM.guesses.items(), (1, 1), (1, 3), (1, 7), (2, 3), (2, 7), (4, 1), (8, 7)})
)
def test_speculation_changes_nothing(lm, golden, plain, sequences, guesses):
    work = jobs(golden, max(8, sequences))
    tokens = passes = 0
    for i in range(0, len(work[0]), sequences):
        part = [w[i : i + sequences] for w in work]
        before = lm.launched
        out = lm.generate(*part, guesses=guesses, steps=2)
        passes += (lm.launched - before) * len(out)
        tokens += sum(map(len, out))
        assert same(out, plain[i : i + len(out)])
    print(f"{sequences} sequences, {guesses} guesses: {tokens / passes:.2f} tokens per pass")


def test_length_limits_hold_with_speculation(lm, golden):
    """max_len ends a sequence in the middle of accepted guesses; min_len suppresses stop tokens."""
    prompts, _, _, seeds = jobs(golden, 8)
    hi = [17, 18, 19, 20, 21, 22, 23, 1]
    expected = lm.generate(prompts, [0] * 8, hi, seeds, guesses=0)
    assert [len(e) for e in expected] == hi
    assert same(lm.generate(prompts, [0] * 8, hi, seeds, guesses=7), expected)
    long = lm.generate(prompts[:4], [400] * 4, [450] * 4, seeds[:4], guesses=0)
    assert all(len(e) >= 400 for e in long)
    assert same(lm.generate(prompts[:4], [400] * 4, [450] * 4, seeds[:4], guesses=3), long)


def test_the_host_hears_of_every_pass(lm):
    """The events of a launch are kept for as many passes as there are places."""
    with pytest.raises(AssertionError):
        lm.graph("decode", *lm.layout(1), len(lm.events) + 1)


def test_calibration_tolerates_other_users_of_the_gpu(lm):
    rng = np.random.default_rng(0)

    def decide(times, margin=0.97):
        """2000 decisions; the measurements are prolonged by random interruptions."""
        noise = rng.exponential(0.5, (2000, 10, len(times)))
        return np.array([consistently_faster(times + n, margin) for n in noise])

    assert np.mean(decide(np.array([1.0, 1.0, 1.0])) > 0) < 0.03  # nothing to gain: the default stays
    assert np.mean(decide(np.array([3.0, 1.0, 1.0])) > 0) > 0.99  # a clear gain is noticed
    assert consistently_faster(np.tile([1.0, 0.9, 0.89], (10, 1)), 0.97) == 1  # the smallest one that is good enough
    assert lm.calibrate() in (2, 4, 8) and lm.layout(1) == (1, 5)
