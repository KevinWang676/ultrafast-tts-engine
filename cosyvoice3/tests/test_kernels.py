"""Checks of the hardware behaviour the hand-written kernels are built on."""

import pytest
import torch

from cv3 import cuda
from cv3.lm import pack_matrix, step_sizes


@pytest.fixture(scope="module")
def mod():
    if not torch.cuda.is_available():
        pytest.skip("needs a GPU")
    torch.zeros(1).cuda()
    return cuda.Module("selftest.cu"), torch.cuda.Stream()


def test_tensor_core_operand_layout(mod):
    m, st = mod
    a, b = torch.randn(16, 16).half(), torch.randn(16, 8).half()
    lane = torch.arange(32)
    r, p = lane // 4, lane % 4
    fa = (
        torch.stack([a[r + 8 * hi, 2 * p + 8 * half + odd] for half in (0, 1) for hi in (0, 1) for odd in (0, 1)], -1)
        .contiguous()
        .cuda()
    )
    fb = torch.stack([b[2 * p + 8 * half + odd, r] for half in (0, 1) for odd in (0, 1)], -1).contiguous().cuda()
    d = torch.zeros(32, 4).cuda()
    m["selftest_mma"](st, 1, 32, fa, fb, d)
    st.synchronize()
    full = a.double() @ b.double()
    ref = torch.stack([full[r + 8 * hi, 2 * p + odd] for hi in (0, 1) for odd in (0, 1)], -1)
    assert (d.cpu() - ref).abs().max() < 1e-5


def test_captured_graphs_are_not_kept(mod, monkeypatch):
    """The copy of a graph that is launched does not need the original."""
    _, stream = mod
    driver, destroyed, codes = cuda.driver(), [], iter((2, 0))
    with torch.cuda.stream(stream):  # on another one, the zero might be written after the first launches
        x = torch.zeros(1, device="cuda")

    class Driver:
        def __getattr__(self, name):
            return getattr(driver, name)

        def cuGraphDestroy(self, graph):
            destroyed.append(graph.value)
            return driver.cuGraphDestroy(graph)

        def cuGraphInstantiateWithFlags(self, *args):
            return next(codes) or driver.cuGraphInstantiateWithFlags(*args)

    def capture(change):
        with torch.cuda.stream(stream), cuda.Graph(stream) as g:
            x.add_(change())
        return g

    monkeypatch.setattr(cuda, "_drv", Driver())
    with pytest.raises(ZeroDivisionError):
        capture(lambda: 1 / 0)
    with pytest.raises(cuda.CudaError) as error:
        capture(lambda: 1)
    assert cuda.out_of_memory(error.value)
    graph = capture(lambda: 1)
    assert len(destroyed) == 3 and all(destroyed)
    for _ in range(5):
        graph.launch()
    stream.synchronize()
    assert x.item() == 5
    graph.close()


def unpacked(hi, lo, scale, bits) -> torch.Tensor:
    """What `pack_matrix` made of a matrix with 32 rows and 128 columns"""
    q = hi.int()  # [rt, G, tile, lane, 8 values]
    q = q[..., [0, 2, 1, 3, 4, 6, 5, 7]]  # a0..a7
    if lo is not None:
        bitsel = torch.tensor([0, 8, 2, 10, 4, 12, 6, 14], device="cuda")
        q = (q << 2) | ((lo.int()[..., None] >> bitsel) & 3)
    q = q - (1 << (bits - 1))
    out = torch.zeros(2, 2, 16, 64).cuda()
    lane = torch.arange(32)
    for i, (half, h, odd) in enumerate((x, y, z) for x in (0, 1) for y in (0, 1) for z in (0, 1)):
        for tile in range(4):
            out[:, :, lane // 4 + 8 * h, tile * 16 + 2 * (lane % 4) + 8 * half + odd] = q[:, :, tile, lane, i].float()
    return (out * scale.float()[..., None]).transpose(1, 2).reshape(32, 128).cpu()


@pytest.mark.parametrize("bits", [8, 10])
def test_block_quantisation_error(mod, bits):
    w = torch.randn(32, 128)
    back = unpacked(*pack_matrix(w, bits, "cuda"), bits)
    step = w.reshape(32, 2, 64).abs().amax(-1) / ((1 << (bits - 1)) - 1)  # quantisation noise: step / sqrt(12)
    rms = (back - w).reshape(32, 2, 64).square().mean(-1).sqrt()
    assert (rms.square().mean() / (step.square() / 12).mean()).sqrt().item() < 1.05


def test_every_weight_can_be_rounded_up_or_down(mod):
    w, up = torch.randn(32, 128), torch.rand(32, 128) < 0.5
    back = unpacked(*pack_matrix(w, 10, "cuda", up.cuda()), 10)
    step = step_sizes(w, 10)
    integer = (w.reshape(32, 2, 64) / step).floor() + up.reshape(32, 2, 64)
    assert (back == (integer.clamp(-512, 511) * step).reshape(32, 128)).all()
    clipped = (w.abs() > 0.999 * w.reshape(32, 2, 64).abs().amax(-1, True).expand(-1, -1, 64).reshape(32, 128)).float()
    assert ((back > w) == up).float().mean() > 0.99 - clipped.mean()


@pytest.mark.parametrize("damage", [lambda b: b"", lambda b: bytes(len(b)), lambda b: b[: len(b) // 2]])
def test_damaged_files_in_the_cache_are_replaced(mod, tmp_path, monkeypatch, damage):
    monkeypatch.setenv("CV3_CACHE_DIR", str(tmp_path))
    code = cuda.compile_cubin("selftest.cu")
    (file,) = tmp_path.iterdir()
    good = file.read_bytes()
    assert good.endswith(code) and cuda.compile_cubin("selftest.cu") == code
    file.write_bytes(damage(good))
    assert cuda.compile_cubin("selftest.cu") == code and file.read_bytes() == good


def test_the_cache_is_dispensable(mod, tmp_path, monkeypatch, caplog):
    (tmp_path / "file").write_bytes(b"")
    monkeypatch.setenv("CV3_CACHE_DIR", str(tmp_path / "file" / "directory"))  # cannot exist
    assert cuda.compile_cubin("selftest.cu") and "compiled again at the next start" in caplog.text
