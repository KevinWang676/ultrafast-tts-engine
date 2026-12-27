"""Formats of the weights: what the files give back, and what the numbers that the kernels read stand for"""

import pytest
import torch

from itts import draft, lm, rounding


def matrix(out: int, n: int, seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.randn(out, n, generator=g) * torch.exp2(torch.randn(out, 1, generator=g).clamp(-2, 2) * 1.5) * 0.2


def unpack(chunks: torch.Tensor, bits: int) -> torch.Tensor:
    """The reverse of lm.pack, written from the kernel's point of view (lm_layers.h).  Every thread has 4 x 2 weights of
    a tile of 16 x 16.  Their high 8 bits stand together for two tiles, then come the low 2 bits, if there are any, and
    the scales of the 16 outputs.  -> [out, in]"""
    R, columns, _ = chunks.shape
    x, out = chunks.int(), torch.zeros(R, 16, columns, 64)
    high = x[..., :1024].view(R, columns, 2, 32, 2, 8)  # pair of tiles, lane, tile, byte
    low = x[..., 1024:1280].view(R, columns, 32, 4, 2) if bits == 10 else None  # lane, tile, byte
    scale = x[..., 1280 if bits == 10 else 1024 :].view(R, columns, 8, 2, 2)  # output, + 8, byte
    scale = (scale[..., 0] | scale[..., 1] << 8).to(torch.int16).view(torch.half).float()
    for lane in range(32):
        for w in range(4):
            for h in range(2):
                code = high[:, :, :, lane, :, (w >> 1) * 4 + 2 * h + (w & 1)].flatten(2)  # [R, columns, 4 tiles]
                if bits == 10:
                    code = code << 2 | low[:, :, lane, :, h] >> 2 * w & 3
                    exponent, fraction = code >> 7 & 3, code & 127
                    value = (
                        torch.where(exponent > 0, (128 + fraction) << (exponent - 1).clamp_min(0), fraction)
                        * torch.where(code >= 512, -1, 1)
                        * 2.0**-21
                    )
                else:
                    value = code - 128.0
                row, col = lane // 4, lane % 4 * 2 + 8 * (w >> 1) + h
                out[:, row + 8 * (w & 1), :, [col, 16 + col, 32 + col, 48 + col]] = (
                    value * scale[:, :, row, w & 1, None]
                )
    return out.view(R * 16, columns * 64)


@pytest.mark.parametrize("bits, error", [(8, 1 / 254), (10, 2.0**-8)])
def test_packing(bits, error):
    m = matrix(48, 256)
    chunks, real = lm.pack(m, bits)
    assert chunks.shape == (3, 4, lm.CHUNK[bits]) and torch.equal(unpack(chunks, bits), real)
    top = m.view(48, 4, 64).abs().amax(-1, keepdim=True)
    assert ((real - m).view(48, 4, 64).abs() / top).max() < 1.01 * error


def test_packing_known_codes():
    """An 8-bit code is never 0, and the outputs that fill up the last tile are zeros"""
    codes, scales = torch.randint(1, 256, (40, 128), dtype=torch.uint8), torch.rand(40, 2).half()
    chunks, real = lm.pack(torch.zeros(40, 128), 8, (codes, scales))
    assert torch.equal(real, ((codes.float() - 128).view(40, 2, 64) * scales.float()[..., None]).view(40, 128))
    whole = unpack(chunks, 8)
    assert torch.equal(whole[:40], real) and not whole[40:].any()


def test_small_floats_are_monotone():
    """10 bits: sign, 2 bits of exponent, 7 of the fraction"""
    x = torch.linspace(0, 1, 4096).repeat_interleave(64).view(4096, 64)
    x[:, 0] = 1.0  # all blocks have the same scale
    code, scale = lm.quantize(x, 10)
    y = lm.dequantize(code, scale, 10)[:, 1]
    assert (y.diff() >= 0).all() and len(y.unique()) > 380
    small = x[:, 1] < 0.06
    assert (y - x[:, 1]).abs().max() < 2.0**-9 + 1e-6 and (y - x[:, 1])[small].abs().max() < 2.0**-10 + 1e-6


def test_rounding_file():
    exact = matrix(32, 128)
    scales = (exact.view(32, 2, 64).abs().amax(-1) / 127).half()
    codes = rounding._floor(exact, scales)
    codes += torch.randint(0, 2, codes.shape)  # above or below
    codes[torch.rand(codes.shape) < 0.01] += 5  # and a few elsewhere
    codes = codes.clamp(1, 255).to(torch.uint8)
    small = rounding.compress(exact, codes, scales)
    again = rounding.restore(exact, small)
    assert torch.equal(again[0], codes) and torch.equal(again[1], scales)
    with pytest.raises(ValueError, match="not those of the rounding"):
        rounding.restore(exact[:16], small)


def test_draft_file():
    g = torch.Generator().manual_seed(0)
    r = lambda *s: torch.randn(*s, generator=g)  # noqa: E731
    net = {f"{name}.weight": r(*shape) for name, shape in draft.SHAPES.items()}
    net |= {
        "fc.bias": r(5120),
        "pr.bias": r(1280),
        "emb.weight": r(8194, 1280),
        "pos.weight": r(803, 1280),
        "scale": torch.tensor(3.0),
    }
    known = dict(layers=(12, 20, 24), tau=torch.tensor(0.8), reach=0.9)
    small = draft.compress(net, **known)
    assert (
        small["layers"] == (12, 20, 24) and small["tau"] == pytest.approx(0.8) and small["reach"] == pytest.approx(0.9)
    )
    for name in draft.SHAPES:
        codes, scales = draft.matrix(small, name, "cpu")
        want = net[name + ".weight"][: draft.TOKENS]
        assert codes.shape == want.shape and codes.min() >= 1 and codes.max() <= 15
        assert (draft.values(codes, scales) - want).std() < 0.12  # 4 bits of a normal distribution
    assert torch.allclose(small["embedding"].float(), 3 * net["emb.weight"], atol=1e-2)
    codes = {
        n: (torch.randint(1, 16, (o, i), dtype=torch.uint8), torch.rand(o, i // 64).half())
        for n, (o, i) in draft.SHAPES.items()
    }
    small = draft.compress(net, codes, **known)
    for name in draft.SHAPES:
        got, want = draft.matrix(small, name, "cpu"), codes[name]
        assert torch.equal(got[0], want[0][: len(got[0])]) and torch.equal(got[1], want[1][: len(got[0])])
    with pytest.raises(ValueError, match="another network"):
        draft.compress(net | {"fc.weight": r(2560, 1280)}, **known)


@torch.inference_mode()
def test_the_calibrated_weights_are_near_the_published_ones(checkpoint, assets, rounded):
    """Near enough that they cannot be those of another model.  What they do to the speech is measured elsewhere
    (docs/ACCEPTANCE.md)"""
    from itts.lm import LAYERS

    _, real = rounded
    assert set(real) == set(rounding.names(LAYERS))
    for name, m in real.items():
        exact = checkpoint[0][name].float()
        assert m.shape == exact.shape and (m - exact).std() / exact.std() < 0.02, name
    head = checkpoint[0]["mel_head.weight"].float()
    assert torch.equal(real["mel_head.weight"][8192:], head[8192:])  # START and STOP
