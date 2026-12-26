"""The language model in PyTorch that the training scripts use, the rounding of weights, and the exact probabilities of
token sequences in benchmarks/failures.py."""

import os
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from .conftest import ASSETS, MODEL
from .reference import ras_law

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "training"), str(ROOT / "benchmarks")]
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


def test_teacher_is_upstreams_model(golden):
    from teacher import Teacher

    teacher, far = Teacher(MODEL), 0.0
    for name, c in golden["cases"].items():
        rec, tokens = c["llm"][0]
        text = torch.cat([rec["prompt_text"], rec["text"]], 1)[0].numpy()
        x = teacher.embed(text, np.concatenate([rec["prompt_speech_token"][0].numpy(), tokens]))[None]
        reference = c["tf_logits"].cuda().double().log_softmax(-1)
        at = torch.arange(c["tf_start"], c["tf_start"] + len(reference), device="cuda")
        got = teacher.logits(x, at).double().log_softmax(-1)
        kl = (reference.exp() * (reference - got)).sum(-1).mean().item()
        print(f"{name}: KL divergence from upstream's own code {kl:.1e}")
        assert kl < 1e-10
        # The same one position at a time, as in failures.generate.
        cache, start, step = [], c["tf_start"] + 1, torch.zeros(1, dtype=torch.int64, device="cuda")
        teacher.logits(x[:, :start], step, cache)
        for i in range(start, start + 20):
            again = teacher.logits(x[:, i : i + 1], step, cache).double().log_softmax(-1)
            far = max(far, (again - got[i - c["tf_start"]]).abs().max().item())
    print(f"one position at a time: log-probabilities differ by {far:.1e} at the most")
    assert far < 3e-4


@pytest.mark.parametrize("instruction", ["", " 请用开心的语气说这句话。"])
def test_predictions_without_a_speech_prompt(instruction):
    """Cross-lingual requests and those with an instruction have none, unlike all cases in `golden`."""
    from failures import generate
    from teacher import Teacher, load

    from cv3.engine import length_bounds
    from cv3.lm import SpeechLM
    from cv3.text import build_tokenizer

    if not (MODEL and os.path.exists(f"{ASSETS}/rounding.pt")):
        pytest.skip("needs CV3_MODEL and assets/")
    tokenizer = build_tokenizer(Path(MODEL) / "CosyVoice-BlankEN")
    texts = (
        f"You are a helpful assistant.{instruction}<|endofprompt|>",
        "今天天气很好，我们一起去公园散步，然后在湖边的餐厅吃午饭。",
    )
    head, spoken = (tokenizer.encode(t).ids for t in texts)
    text, bounds = head + spoken, length_bounds("instruct" if instruction else "cross_lingual", head, spoken)
    lm = SpeechLM(load(f"{MODEL}/llm.pt"), load(f"{ASSETS}/draft.pt"), load(f"{ASSETS}/rounding.pt"))
    teacher, bf16 = Teacher(MODEL), Teacher(MODEL, torch.bfloat16)
    torch.manual_seed(0)
    prompt, apart = teacher.embed(text, [])[None], []
    for speech in generate(teacher, prompt, *bounds, 16):
        x = teacher.embed(text, speech)
        at = torch.arange(prompt.shape[1] - 1, len(x), device="cuda")
        reference = teacher.logits(x[None], at).double().log_softmax(-1)
        for logits in (lm.score(x.cpu().numpy())[at[0] :], bf16.logits(bf16.embed(text, speech)[None], at)):
            got = logits.double().log_softmax(-1)
            apart.append((reference.exp() * (reference - got)).sum(-1).mean().item())
    engine, rough = np.reshape(apart, (-1, 2)).mean(0)
    print(f"KL divergence from fp32: engine {engine:.1e}, bf16 {rough:.1e}")
    assert engine < min(1e-4, rough / 3)


def test_errors_of_the_rounded_weights_compensate_in_the_products():
    from rounding import BITS, round_up

    from cv3.lm import step_sizes

    g = torch.Generator("cuda").manual_seed(0)
    x = torch.randn(4096, 16, device="cuda", generator=g) @ torch.randn(16, 128, device="cuda", generator=g)
    x += 0.3 * torch.randn(4096, 128, device="cuda", generator=g) + torch.randn(128, device="cuda", generator=g)
    w = torch.randn(32, 128, device="cuda", generator=g)
    step = step_sizes(w, BITS)
    scaled, up = w.reshape(32, 2, 64) / step, round_up(w, x[:2048].T @ x[:2048] / 2048)

    def error(integers):  # for inputs that were not used for the choice
        return ((integers * step).reshape(w.shape) - w) @ x[2048:].T

    chosen, nearest = error(scaled.floor() + up.reshape(scaled.shape)), error(scaled.round())
    ratio = (chosen.square().mean() / nearest.square().mean()).sqrt().item()
    print(f"error of the products: {ratio:.2f} of what it is with the nearest integers")
    assert ratio < 0.5


def test_probability_of_sequences():
    from failures import CODES, END, NONE, SPEECH_VOCAB, law, probabilities

    rng = np.random.default_rng(0)
    low, high, half, sequences = 6, 24, 10, []
    logits = rng.normal(0, 1, (6, high, SPEECH_VOCAB))
    for i in range(6):
        hot = rng.choice(CODES, 12, replace=False)
        logits[i][:, hot] += rng.uniform(5, 9, (high, 12))
        sequences.append(rng.choice(hot, high if i == 0 else rng.integers(12, high)))
    logits[:, :, CODES + 1] += 7  # an end is likely
    expected, early = [], []
    for x, s in zip(logits, sequences):
        total = ends = 0.0
        for step in range(min(len(s) + 1, high)):
            p = np.exp(x[step] - x[step].max())
            if step < low:
                p[CODES:] = 0
            p = ras_law(p / p.sum(), s[:step])
            chance = p[s[step]] if step < len(s) else p[CODES:].sum()
            total += np.log(chance) if chance else -np.inf
            ends += p[CODES:].sum() if step < half else 0
        expected.append(total)
        early.append(ends)
    got = probabilities(torch.from_numpy(logits).cuda(), sequences, low, high, half)
    assert np.isfinite(expected).sum() >= 3  # some sequences are impossible, also for upstream
    assert min(early) > 0.01
    np.testing.assert_allclose(torch.stack(got).cpu().numpy(), [expected, early], rtol=0, atol=1e-9)
    everything = law(torch.from_numpy(logits[0]).cuda(), torch.full((high, 10), NONE).cuda(), torch.zeros(high).bool())
    assert everything.shape == (high, END + 1) and (everything.sum(-1) - 1).abs().max() < 1e-12


def test_difference_of_two_rates():
    """Weighting is unbiased, says how exact it is, and is more exact than counting."""
    from failures import difference, on_the_edge

    rng, n, trials = np.random.default_rng(0), 400, 400
    p = rng.dirichlet(np.ones(60))
    q = p * np.exp(rng.normal(0, 0.1, 60))
    q /= q.sum()
    fails = (np.arange(60) % 4 == 0).astype(float)
    chance = rng.uniform(0, 0.5, 60)  # of a failure on the way, and different under q
    for of_p, of_q in ((fails, fails), (chance, chance * np.exp(rng.normal(0, 0.1, 60)))):
        found, counted = [], []
        for _ in range(trials):
            s = np.concatenate([rng.choice(60, n, p=p), rng.choice(60, n, p=q)])
            found.append(difference(*(torch.from_numpy(x[s]) for x in (of_p, of_q, np.log(p), np.log(q)))))
            counted.append(100 * (of_q[s[n:]].mean() - of_p[s[:n]].mean()))
        change, error = np.array(found).T
        assert abs(change.mean() - 100 * (q @ of_q - p @ of_p)) < 4 * change.std() / trials**0.5
        np.testing.assert_allclose(error.mean(), change.std(), rtol=0.15)
        assert change.std() < 0.3 * np.std(counted)
    # A sequence that is impossible under the model it was drawn from counts as equally probable under both.
    log_p, log_q, event = (torch.from_numpy(x[s]) for x in (np.log(p), np.log(q), fails))
    with_edge = event.clone(), event.clone(), log_p.clone(), log_q
    with_edge[2][event.argmax()] = -np.inf
    assert on_the_edge(*with_edge[2:]).sum() == 1
    event[event.argmax()] = 0
    assert difference(*with_edge) == difference(event, event, log_p, log_q)
