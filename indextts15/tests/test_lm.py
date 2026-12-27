"""The kernels of the language model against plain PyTorch with the same rounded weights, and that against upstream's
own results.

Two launches never differ in what they compute for the same positions, whatever else they compute.  So these tests
compare bits wherever they can."""

import ctypes as C

import numpy as np
import pytest
import torch

from . import reference
from .conftest import level
from .reference import START, START_TEXT, STOP, STOP_TEXT, D, V

SLOTS = 16


@pytest.fixture(scope="module")
def lm(rounded, assets):
    from itts.lm import LM

    return LM(rounded[0], assets[1], slots=SLOTS)


@pytest.fixture(scope="module")
def rows(checkpoint, lm):
    from itts.rows import Rows

    with torch.inference_mode():
        return Rows(checkpoint[0], lm.buf["kv"], lm.buf["ks"], SLOTS, lm.PT, vectors=SLOTS * 32, latents=1024)


@pytest.fixture(scope="module")
def plain(checkpoint, rounded):
    return reference.GPT(checkpoint[0], rounded[1], rounded_cache=True)


@pytest.fixture(scope="module")
def exact(checkpoint):
    return reference.GPT(checkpoint[0])


@pytest.fixture(scope="module")
def stream():
    return torch.cuda.Stream()


def run_rows(rows, stream, r: np.ndarray, vectors: torch.Tensor | None = None, decoder: bool = False) -> torch.Tensor:
    """-> residual behind the last layer"""
    if vectors is not None:
        rows.buf["upload"][: len(vectors)] = vectors
        torch.cuda.synchronize()
    rows.run(stream, r, int(r["limit"].max()), decoder=decoder)
    stream.synchronize()
    assert not rows.h_error.item()
    residual = rows.buf["xr"][: len(r)].clone()
    torch.cuda.synchronize()  # before the next launch, on another stream, overwrites it
    return residual


# ---- what the tests rely on ----------------------------------------------------------------------
NOISE = """
#include "lm_sample.h"
extern "C" __global__ void noises(u32 low, u32 high, u32 step, float* out) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < V) out[i] = noise(low, high, step, i);
}
"""


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_random_numbers_are_those_of_torch(tmp_path, monkeypatch):
    """Bit by bit"""
    from itts import cuda

    for header in cuda._KERNEL_DIR.glob("*.h"):
        (tmp_path / header.name).write_bytes(header.read_bytes())
    (tmp_path / "noise.cu").write_text(NOISE)
    monkeypatch.setattr(cuda, "_KERNEL_DIR", tmp_path)
    monkeypatch.setenv("INDEXTTS_CACHE_DIR", str(tmp_path))
    kernel, stream, out = (
        cuda.Module("noise.cu", {"WBITS": 8})["noises"],
        torch.cuda.current_stream(),
        torch.empty(V, device="cuda"),
    )
    for seed in (0, 8, 2**32 + 5, 2**64 - 3):
        g = torch.Generator("cuda").manual_seed(seed - 2**64 if seed >= 2**63 else seed)
        for step in range(5):
            theirs = torch.empty(V, device="cuda").exponential_(generator=g)
            kernel(stream, 65, 128, *(C.c_uint32(x) for x in (seed & 0xFFFFFFFF, seed >> 32, step)), out)
            assert torch.equal(theirs, out)
            plain = reference.noise(seed, torch.tensor(step, device="cuda"), torch.arange(V, device="cuda"))
            assert (plain - theirs).abs().max() < 2e-6  # with a better logarithm


@torch.inference_mode()
def test_the_plain_model_draws_upstreams_tokens(exact, sentences):
    """Upstream computes with half precision, so a few draws end differently"""
    wrong = total = 0
    for s in sentences:
        cache: list = []
        prompt = exact.prompt(s.conditions, s.ids)
        x = torch.cat([prompt, exact.speech(s.tokens[:-1], list(range(2, len(s.tokens) + 1)))])
        logits = exact.logits(exact.run(x, cache)[len(prompt) - 1 :])
        drawn, _ = reference.draw(logits, reference.seen(s.tokens, list(range(len(prompt)))), s.seed)
        wrong += (drawn != torch.tensor(s.tokens, device="cuda")).sum().item()
        total += len(s.tokens)
    print(f"{wrong} of {total} tokens differ")
    assert total > 5000 and wrong < 0.006 * total


# ---- single passes of the decoder ----------------------------------------------------------------
def run_pass(lm, stream, rows: np.ndarray, vectors: torch.Tensor | None = None, R: int = 8):
    """-> residual behind the last layer, logits"""
    from itts import cuda
    from itts.lm import ROW

    every = np.zeros(lm.tiles * 8, ROW)
    every["slot"] = -1
    every[: len(rows)] = rows
    torch.cuda.synchronize()
    if vectors is not None:
        lm.buf["upload"][: len(vectors)] = vectors
        torch.cuda.synchronize()
    with torch.cuda.stream(stream):
        cuda.upload(every.view(np.int32).reshape(-1, 8), lm.buf["row"])
        lm.launch(stream, len(rows), R=R)
    stream.synchronize()
    assert not lm.h_error.item()
    n = len(rows)
    return lm.buf["xr"][:n].clone(), lm.buf["logits"][:n, :V].clone()


def chain(slot: int, first: int, tokens: list[int], places: list[int], R: int) -> np.ndarray:
    """The positions first, first + 1, ..., of which each row sees those before it"""
    from itts.lm import ROW

    r = np.zeros(R, ROW)
    r["slot"] = -1
    for i, (t, p) in enumerate(zip(tokens, places)):
        r[i] = (slot, t, p, first + i, first, (2 << i) - 1, (0, 0))
    return r


@torch.inference_mode()
def test_passes_of_every_shape(lm, stream, plain, sentences):
    s = sentences[0]
    prompt = plain.prompt(s.conditions, s.ids)
    P, places = len(prompt), list(range(2, len(s.tokens) + 1))
    x = torch.cat([prompt, plain.speech(s.tokens[:-1], places)])
    residual = plain.run(x)
    logits = plain.logits(residual)
    for a in range(0, P, 8):  # the prompt, for four sequences at the same time
        n = min(8, P - a)
        vectors = torch.zeros(32, D, device="cuda")
        for slot in range(4):
            vectors[slot * 8 : slot * 8 + n] = prompt[a : a + n]
        got = run_pass(lm, stream, np.concatenate([chain(slot, a, [-1] * n, [0] * n, 8) for slot in range(4)]), vectors)
        for slot in range(4):
            part = slice(slot * 8, slot * 8 + n)
            assert torch.equal(got[0][part], got[0][:n]) and torch.equal(got[1][part], got[1][:n])
        assert level(got[0][:n], residual[a : a + n]) < -52, a
    known: dict[int, tuple] = {}
    for copies, n, R in [
        (1, 1, 8),
        (1, 5, 8),
        (1, 8, 8),
        (1, 3, 4),
        (3, 2, 2),
        (1, 9, 16),
        (2, 8, 8),
        (4, 7, 8),
        (2, 9, 16),
        (4, 1, 1),
        (1, 9, 32),
        (4, 4, 4),
    ]:
        errors = []
        for k in range(0, 80, n):
            tokens, where = s.tokens[k : k + n], places[k : k + n]
            x_, l_ = run_pass(
                lm, stream, np.concatenate([chain(slot, P + k, tokens, where, R) for slot in range(copies)]), R=R
            )
            for slot in range(copies):
                for i in range(len(tokens)):
                    row = x_[slot * R + i], l_[slot * R + i]
                    first = known.setdefault(k + i, row)
                    assert torch.equal(first[0], row[0]) and torch.equal(first[1], row[1]), (copies, n, R, k + i)
            errors.append(level(l_[: len(tokens)], logits[P + k : P + k + len(tokens)]))
        assert max(errors) < -50 and np.mean(errors) < -58, (copies, n, R, errors)


# ---- generation ----------------------------------------------------------------------------------
def admit(lm, rows, stream, jobs, most: int) -> list:
    """Puts the prompts into the caches 0, 1, ..."""
    from itts.engine import positions
    from itts.lm import Start

    torch.cuda.synchronize()
    lm.h_state.zero_()
    lm.h_out.zero_()
    places = []
    for slot, s in enumerate(jobs):
        text = [START_TEXT, *s.ids, STOP_TEXT]
        run_rows(
            rows,
            stream,
            positions(slot, 0, [-1 - j for j in range(32)] + [V + t for t in text], [0] * 32 + list(range(len(text)))),
            s.conditions,
            decoder=True,
        )
        length = 32 + len(text) + 1
        places.append(Start(slot, length - 1, min(804 - length, most), 2, length, (s.seed & 0xFFFFFFFF, s.seed >> 32)))
    return places


def generate(lm, rows, stream, jobs, layout: tuple[int, int, int], passes: int = 8, most: int = 768) -> list[list[int]]:
    """What the engine does for sentences that come and go together.  layout: rows and columns of each, depth of the
    guesses"""
    (R, C, depth), S = layout, len(jobs)
    places = admit(lm, rows, stream, jobs, most)
    longest, state = max(p.len for p in places) + 1, lm.h_state.numpy()
    for _ in range(200):
        reach = longest + int((state[:S] & 0xFFFFFF).max()) + passes * 9 + 16
        lm.launch(
            stream,
            S * R,
            passes=passes,
            S=S,
            C_=C,
            depth=depth,
            positions=min(reach, (lm.PT - 2) * 16),
            before=R,
            places=places,
        )
        stream.synchronize()
        assert not lm.h_error.item()
        if (state[:S] >> 24).all():
            return [(lm.h_out[slot, : state[slot] & 0xFFFFFF] - 1).tolist() for slot in range(S)]
        places = list(range(S))
    raise AssertionError("the sentences do not end")


LAYOUTS = [
    (1, (16, 8, 8)),
    (1, (8, 8, 8)),
    (1, (32, 8, 8)),
    (2, (8, 4, 8)),
    (2, (16, 8, 8)),
    (4, (4, 2, 8)),
    (4, (8, 4, 8)),
    (8, (2, 1, 8)),
    (8, (4, 2, 4)),
    (12, (1, 1, 8)),
    (12, (2, 1, 1)),
]


@pytest.fixture(scope="module")
def drawn(lm, rows, stream, sentences):
    """The tokens of twelve sentences, one at a time, with seeds of all sizes"""
    jobs = [s._replace(seed=(8 + i) if i % 3 else (2**64 - 1 - i)) for i, s in enumerate(sentences[:12])]
    with torch.inference_mode():
        return jobs, [generate(lm, rows, stream, [s], (16, 8, 8))[0] for s in jobs]


@torch.inference_mode()
def test_tokens_are_those_of_the_plain_model(drawn, plain, checkpoint):
    """That is, those that it would draw behind the same tokens"""
    from itts.lm import pack
    from itts.rounding import names

    # the cache of the decoder has the prompt from lm_rows.cu, whose weights have 10 bits
    ten = {
        n: pack(checkpoint[0][n].T.cuda().float().contiguous(), 10)[1].T.contiguous()
        for n in names(24)
        if n != "mel_head.weight"
    }
    prompts = reference.GPT(checkpoint[0], ten, rounded_cache=True)
    wrong = total = 0
    for s, tokens in zip(*drawn):
        prompt, cache = plain.prompt(s.conditions, s.ids), []
        prompts.run(prompt[:-1], cache)
        x = torch.cat([prompt[-1:], plain.speech(tokens[:-1], list(range(2, len(tokens) + 1)))])
        logits = plain.logits(plain.run(x, cache))
        want, law = reference.draw(logits, reference.seen(tokens, list(range(len(prompt)))), s.seed)
        t = torch.tensor(tokens, device="cuda")
        for i in (want != t).nonzero()[:, 0].tolist():
            q = reference.noise(s.seed, torch.tensor(i, device="cuda"), torch.arange(V, device="cuda"))
            ours, theirs = ((law[i] / q)[n].item() for n in (tokens[i], want[i]))
            print(f"{s.case} token {i} of {len(tokens)}: {tokens[i]}, not {want[i].item()}; {ours:.4g} : {theirs:.4g}")
        wrong += (want != t).sum().item()
        total += len(tokens)
        assert tokens[-1] == STOP and STOP not in tokens[:-1] and START not in tokens
    print(f"{wrong} of {total} tokens differ")
    assert total > 2000 and wrong < 0.01 * total


@torch.inference_mode()
@pytest.mark.parametrize("together, layout", LAYOUTS)
def test_tokens_do_not_depend_on_the_layout(lm, rows, stream, drawn, together, layout):
    jobs, want = drawn
    for a in range(0, 12, together)[:3]:
        assert generate(lm, rows, stream, jobs[a : a + together], layout) == want[a : a + together]


@torch.inference_mode()
def test_any_word_may_be_in_the_cache(lm, rows, stream, drawn):
    """The kernel fetches keys and values ahead of time and asks for the next ones when an answer has come, whatever
    that is.  This word once made the next address odd, and that stops the GPU.  About one in 17,000 requests leaves it
    in the cache"""
    jobs, want = drawn
    for name in ("kv", "ks"):
        lm.buf[name].view(torch.int32).fill_(0x12345679)  # (the prompts overwrite their own positions only)
    assert generate(lm, rows, stream, jobs[:4], (4, 2, 8)) == want[:4]


@torch.inference_mode()
def test_drawing_from_all_logits(rounded, assets, checkpoint, stream, drawn):
    """The kernel draws from the best 8 tokens of every SM.  If these may not contain the best 30 of all, it looks at
    all logits.  With the best 2 of every SM, that is the rule"""
    from itts.lm import LM
    from itts.rows import Rows

    jobs, want = drawn
    other = LM(rounded[0], assets[1], slots=2, LISTED=2, ONLY=2)
    their_rows = Rows(checkpoint[0], other.buf["kv"], other.buf["ks"], 2, other.PT, vectors=64)
    assert generate(other, their_rows, stream, jobs[1:2], (16, 8, 8)) == want[1:2]


@torch.inference_mode()
def test_a_missing_block_is_reported(rounded, stream, monkeypatch):
    """The others do not wait for it forever, and the host gets to know that the results are worth nothing"""
    from itts import lm as module

    lm = module.LM(rounded[0], slots=1, positions=64, tiles=1, PATIENCE=1000, ONLY=1)
    monkeypatch.setattr(module, "SMS", module.SMS - 1)
    lm.launch(stream, 8)
    stream.synchronize()
    assert lm.h_error.item() == 1


def test_the_weights_end_with_a_whole_window(lm):
    """That is how the kernel fetches them, and behind the end there may be no memory"""
    from itts.lm import WINDOW

    assert len(lm.weights) % WINDOW == 0
    assert len(lm.weights) - lm.buf["w"].nbytes - lm.buf["dw"].nbytes < WINDOW


@torch.inference_mode()
def test_tokens_do_not_depend_on_the_draft_network(lm, rows, stream, drawn, checkpoint, rounded, assets):
    """With one that guesses nothing but nonsense, the same is said more slowly"""
    from itts.lm import LM
    from itts.rows import Rows

    jobs, want = drawn
    packed, scales = assets[1]["head"]
    other = LM(rounded[0], assets[1] | {"head": (packed.roll(1000, 0), scales.roll(1000, 0))}, slots=2)
    their_rows = Rows(checkpoint[0], other.buf["kv"], other.buf["ks"], 2, other.PT, vectors=64)
    launches = lm.launches
    assert generate(lm, rows, stream, jobs[1:2], (16, 8, 8)) == want[1:2]
    good = lm.launches - launches
    assert generate(other, their_rows, stream, jobs[1:2], (16, 8, 8)) == want[1:2]
    print(f"{good} launches with the network, {other.launches} with nonsense")
    assert other.launches > 1.5 * good


@torch.inference_mode()
def test_the_length_is_limited(lm, rows, stream, drawn):
    jobs, want = drawn
    for most in (1, 2, 3, 40, 41):
        got = generate(lm, rows, stream, jobs[1:4], (4, 2, 8), most=most)
        assert got == [t[:most] for t in want[1:4]]


@torch.inference_mode()
def test_a_launch_in_which_nobody_goes_on(lm, rows, stream, drawn):
    """The next one refers to its places, not to those of the launch before it"""
    both = admit(lm, rows, stream, drawn[0][:2], 768)
    both[1].most = 1  # so it has ended after the first pass

    def words(R: int, before: int, places: list) -> list[int]:
        """What the host finds behind another launch: the number of tokens, and the state << 24"""
        lm.launch(stream, len(places) * R, S=len(places), C_=4, before=before, places=places)
        stream.synchronize()
        assert not lm.h_error.item()
        return lm.h_state[:2].tolist()

    first = words(8, 8, both)
    assert 0 < first[0] < 1 << 24 and first[1] == 2 << 24 | 1
    assert words(16, 8, [1]) == first  # only the one that has ended
    assert words(16, 16, [0]) == first  # the same one


# ---- prompts and latent vectors ------------------------------------------------------------------
@torch.inference_mode()
def test_latent_vectors(rows, stream, exact, sentences):
    """Upstream's second pass, with fp32: every number is wanted, and must not depend on how the work is divided"""
    from itts.engine import positions

    whole = {}
    for slot, s in enumerate((sentences[0], sentences[3], max(sentences, key=lambda s: len(s.tokens)))):
        text, codes = [START_TEXT, *s.ids, STOP_TEXT], s.tokens[:-2]
        P, n = 32 + len(text), len(codes)
        prompt = positions(
            slot, 0, [-1 - j for j in range(32)] + [V + t for t in text], [0] * 32 + list(range(len(text)))
        )
        speech = positions(slot, P, [START, *codes[:-1]], list(range(n)))
        run_rows(rows, stream, prompt, s.conditions)
        pieces = [run_rows(rows, stream, speech[a : a + 384])[: n - a] for a in range(0, n, 384)]
        rows.buf["xr"][: len(pieces[0])] = pieces[0]
        torch.cuda.synchronize()
        rows.latents(stream, 0, len(pieces[0]), 0)
        stream.synchronize()
        got, want = rows.buf["latent"][: len(pieces[0])].clone(), exact.latents(s.conditions, s.ids, codes)
        torch.cuda.synchronize()
        error = level(got, want[: len(got)])
        print(f"{s.case}: {n} tokens, {error:.1f} dB")
        assert len(want) == n and error < -52
        for size in (8, 40, 96):
            again = torch.cat([run_rows(rows, stream, speech[a : a + size]) for a in range(0, len(speech), size)])[:n]
            assert torch.equal(again, torch.cat(pieces))
        whole[slot] = prompt, speech, s, torch.cat(pieces)
    # two sentences at once, the other one first, in other caches
    (pa, sa, a, xa), (pb, sb, b, xb) = whole[0], whole[1]
    moved = []
    for r, slot, shift in ((pb.copy(), 5, 0), (pa.copy(), 4, 32)):
        r["slot"][r["slot"] >= 0] = slot
        r["tok"][r["tok"] < 0] -= shift
        moved.append(r)
    run_rows(rows, stream, np.concatenate(moved), torch.cat([b.conditions, a.conditions]))
    moved = []
    for r, slot in ((sb.copy(), 5), (sa.copy(), 4)):
        r["slot"][r["slot"] >= 0] = slot
        moved.append(r)
    both = run_rows(rows, stream, np.concatenate(moved))
    assert torch.equal(both[: len(xb)], xb) and torch.equal(both[len(sb) : len(sb) + len(xa)], xa)
