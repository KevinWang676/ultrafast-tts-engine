"""Minimal bridge between PyTorch and hand-written CUDA kernels.

Kernels are compiled from source with NVRTC (shipped inside the PyTorch wheels, so no CUDA toolkit is needed on the
serving host), cached on disk by content hash, and launched through the driver API on PyTorch's own context/streams.
"""

from __future__ import annotations

import ctypes as C
import glob
import hashlib
import logging
import os
import site
import struct
from pathlib import Path

import torch

from . import files

log = logging.getLogger("indextts")
_KERNEL_DIR = Path(__file__).with_name("kernels")
NULL = C.c_void_p(None)
SMS = 128  # processors of the GPU that the kernels are laid out for, an RTX 4090
_drv: C.CDLL | None = None
_rtc: C.CDLL | None = None


class CudaError(RuntimeError):
    pass


def out_of_memory(error: BaseException) -> bool:
    """PyTorch has a class of its own only for failures of its allocator.  Those of the driver (graphs, pinned memory)
    and of the CUDA libraries have to be told from their text.  cuDNN says that it found no way to compute something
    when it had no memory to try one."""
    texts = "out of memory", "_ALLOC_FAILED", "unable to find an engine", "valid cuDNN algorithm"
    return isinstance(error, torch.cuda.OutOfMemoryError) or any(s in str(error) for s in texts)


def driver() -> C.CDLL:
    global _drv
    if _drv is None:
        lib = C.CDLL("libcuda.so.1")
        lib.cuLaunchKernel.argtypes = [C.c_void_p] + [C.c_uint] * 7 + [C.c_void_p, C.POINTER(C.c_void_p), C.c_void_p]
        lib.cuModuleGetFunction.argtypes = [C.POINTER(C.c_void_p), C.c_void_p, C.c_char_p]
        lib.cuModuleLoadData.argtypes = [C.POINTER(C.c_void_p), C.c_char_p]
        lib.cuModuleGetGlobal_v2.argtypes = [C.POINTER(C.c_ulonglong), C.POINTER(C.c_size_t), C.c_void_p, C.c_char_p]
        lib.cuMemcpyHtoD_v2.argtypes = [C.c_ulonglong, C.c_void_p, C.c_size_t]
        lib.cuStreamBeginCapture_v2.argtypes = [C.c_void_p, C.c_int]
        lib.cuStreamEndCapture.argtypes = [C.c_void_p, C.POINTER(C.c_void_p)]
        lib.cuGraphInstantiateWithFlags.argtypes = [C.POINTER(C.c_void_p), C.c_void_p, C.c_ulonglong]
        lib.cuGraphLaunch.argtypes = [C.c_void_p, C.c_void_p]
        lib.cuGraphDestroy.argtypes = [C.c_void_p]
        lib.cuGraphExecDestroy.argtypes = [C.c_void_p]
        lib.cuMemHostGetDevicePointer_v2.argtypes = [C.POINTER(C.c_ulonglong), C.c_void_p, C.c_uint]
        _drv = lib
    return _drv


def check(code: int, what: str = "cuda") -> None:
    if code:
        s = C.c_char_p()
        driver().cuGetErrorString(code, C.byref(s))
        raise CudaError(f"{what}: {(s.value or b'?').decode()} ({code})")


def _nvrtc() -> C.CDLL:
    global _rtc
    if _rtc is None:
        roots = [Path(torch.__file__).parent / "lib", *map(Path, site.getsitepackages())]
        names = [
            p
            for r in roots
            for p in (glob.glob(f"{r}/libnvrtc*.so.12*") + glob.glob(f"{r}/nvidia/cuda_nvrtc/lib/libnvrtc.so.12*"))
        ]
        for name in [*(n for n in names if "builtins" not in n), "libnvrtc.so.12", "libnvrtc.so"]:
            try:
                _rtc = C.CDLL(name)
                break
            except OSError:
                continue
        else:
            raise CudaError("libnvrtc not found; install the nvidia-cuda-nvrtc-cu12 wheel")
    return _rtc


def cache_dir() -> Path:
    """For what is made at the first start: compiled kernels, grammars of the text front end"""
    return Path(os.environ.get("INDEXTTS_CACHE_DIR") or Path.home() / ".cache" / "indextts-engine")


def compile_cubin(source: str, defines: dict[str, object] | None = None, registers: int | None = None) -> bytes:
    """Compile kernels/<source> for the current GPU; results are cached under $INDEXTTS_CACHE_DIR."""
    text = {p.name: p.read_bytes() for p in sorted(_KERNEL_DIR.glob("*.h"))}
    src = (_KERNEL_DIR / source).read_bytes()
    major, minor = torch.cuda.get_device_capability()
    opts = [f"-arch=sm_{major}{minor}", "-std=c++17", "-default-device"] + [
        f"-D{k}={v}" for k, v in (defines or {}).items()
    ]
    if registers:
        opts.append(f"-maxrregcount={registers}")
    rtc = _nvrtc()
    ver = (C.c_int * 2)()
    rtc.nvrtcVersion(C.byref(ver, 0), C.byref(ver, 4))
    digest = hashlib.sha256(
        b"\0".join([src, *(k.encode() + v for k, v in text.items()), " ".join(opts).encode(), bytes(ver)])
    ).hexdigest()[:24]
    path = cache_dir() / f"{Path(source).stem}-{digest}.cubin"
    if code := files.read(path):
        return code
    prog = C.c_void_p()
    heads, names = list(text.values()), [k.encode() for k in text]
    rc = rtc.nvrtcCreateProgram(
        C.byref(prog),
        src,
        source.encode(),
        len(heads),
        (C.c_char_p * len(heads))(*heads),
        (C.c_char_p * len(names))(*names),
    )
    if rc:
        raise CudaError(f"nvrtcCreateProgram failed ({rc})")
    rc = rtc.nvrtcCompileProgram(prog, len(opts), (C.c_char_p * len(opts))(*(o.encode() for o in opts)))
    if rc:
        n = C.c_size_t()
        rtc.nvrtcGetProgramLogSize(prog, C.byref(n))
        report = C.create_string_buffer(n.value)
        rtc.nvrtcGetProgramLog(prog, report)
        raise CudaError(f"compiling {source} failed:\n{report.value.decode(errors='replace')}")
    n = C.c_size_t()
    rc = rtc.nvrtcGetCUBINSize(prog, C.byref(n))
    out = C.create_string_buffer(n.value)
    rc = rc or rtc.nvrtcGetCUBIN(prog, out)
    if rc:
        raise CudaError(f"no code for {source} ({rc})")
    rtc.nvrtcDestroyProgram(C.byref(prog))
    try:
        files.write(path, out.raw)
    except OSError as exc:
        log.warning("%s has to be compiled again at the next start, because it cannot be kept: %s", source, exc)
    return out.raw


def bind_context() -> None:
    """Make PyTorch's (primary) context current for driver-API calls on this thread."""
    torch.cuda.current_stream().synchronize()
    ctx, dev, d = C.c_void_p(), C.c_int(), driver()
    check(d.cuCtxGetCurrent(C.byref(ctx)), "cuCtxGetCurrent")
    if not ctx.value:
        check(d.cuDeviceGet(C.byref(dev), torch.cuda.current_device()), "cuDeviceGet")
        check(d.cuDevicePrimaryCtxRetain(C.byref(ctx), dev), "cuDevicePrimaryCtxRetain")
        check(d.cuCtxSetCurrent(ctx), "cuCtxSetCurrent")


def drain() -> None:
    """Waits for the caller's stream.  Constructors end with it, because they fill memory there that is used on another
    stream, which would not wait.  Next to other processes, one stream can be many milliseconds behind another."""
    torch.cuda.current_stream().synchronize()


class Module:
    """`carveout` (percent) fixes how each SM splits its on-chip memory between shared memory and L1, `registers` is the
    most that a thread may use."""

    def __init__(
        self,
        source: str,
        defines: dict[str, object] | None = None,
        carveout: int | None = None,
        registers: int | None = None,
    ):
        bind_context()
        self.carveout = carveout
        self.handle = C.c_void_p()
        check(
            driver().cuModuleLoadData(C.byref(self.handle), compile_cubin(source, defines, registers)), f"load {source}"
        )
        self._fns: dict[str, Kernel] = {}

    def set_global(self, name: str, value: C.Structure) -> None:
        """Fills a __constant__ variable of the module."""
        at, size = C.c_ulonglong(), C.c_size_t()
        check(driver().cuModuleGetGlobal_v2(C.byref(at), C.byref(size), self.handle, name.encode()), name)
        assert size.value == C.sizeof(value), f"{name}: {size.value} bytes, not {C.sizeof(value)}"
        check(driver().cuMemcpyHtoD_v2(at, C.byref(value), size), f"set {name}")

    def __getitem__(self, name: str) -> Kernel:
        if name not in self._fns:
            f = C.c_void_p()
            check(driver().cuModuleGetFunction(C.byref(f), self.handle, name.encode()), name)
            if self.carveout is not None:
                check(driver().cuFuncSetAttribute(f, 9, C.c_int(self.carveout)), f"{name} carveout")
            self._fns[name] = Kernel(name, f)
        return self._fns[name]


class Kernel:
    def __init__(self, name: str, handle: C.c_void_p):
        self.name, self.handle, self._shared = name, handle, 0

    def __call__(self, stream: torch.cuda.Stream, blocks: int, threads: int, *args, shared: int = 0) -> None:
        """Arguments: tensors (device pointer), ints (int32), floats (float32) or ctypes values/structures.
        `shared` is the dynamic shared memory per block in bytes (opt-in is handled here)."""
        if shared > self._shared:
            check(driver().cuFuncSetAttribute(self.handle, 8, C.c_int(shared)), f"{self.name} shared memory")
            self._shared = shared
        vals = []
        for a in args:
            if isinstance(a, torch.Tensor):
                a = C.c_void_p(a.data_ptr())
            elif isinstance(a, int):
                a = C.c_int(a)
            elif isinstance(a, float):
                a = C.c_float(a)
            vals.append(a)
        ptrs = (C.c_void_p * max(len(vals), 1))(*(C.addressof(v) for v in vals))
        check(
            driver().cuLaunchKernel(self.handle, blocks, 1, 1, threads, 1, 1, shared, stream.cuda_stream, ptrs, None),
            self.name,
        )

    def info(self) -> dict[str, int]:
        out = {}
        for name, attr in (("max_threads", 0), ("shared", 1), ("local", 3), ("regs", 4)):
            v = C.c_int()
            check(driver().cuFuncGetAttribute(C.byref(v), attr, self.handle))
            out[name] = v.value
        return out


class Call:
    """A kernel whose only argument is a structure: takes the CPU less time than `Kernel`, for many short launches"""

    def __init__(self, kernel: Kernel, layout: str, threads: int):
        """layout: of the structure, as in the module struct"""
        self.name, self.handle, self.threads = kernel.name, kernel.handle, threads
        self.pack, size = struct.Struct(layout).pack_into, struct.calcsize(layout)
        self.data = C.create_string_buffer(size + 8)  # the driver takes a copy, rounded up to the alignment
        self.args = (C.c_void_p * 1)(C.addressof(self.data))

    def __call__(self, stream: int, blocks: int, *values: int) -> None:
        """stream: its handle"""
        self.pack(self.data, 0, *values)
        code = driver().cuLaunchKernel(self.handle, blocks, 1, 1, self.threads, 1, 1, 0, stream, self.args, None)
        if code:
            check(code, self.name)


class Graph:
    """CUDA graph captured from everything launched on `stream` inside the `with` block.

    While a graph runs, nothing else of the same process may run on the GPU, neither on another stream nor on a parallel
    branch of the graph.  Otherwise the process sooner or later dies of an "illegal memory access" when other processes
    use the card, too, whatever the kernels do: docs/results/details.txt."""

    def __init__(self, stream: torch.cuda.Stream):
        self.stream, self._exec = stream, C.c_void_p()

    def __enter__(self) -> Graph:
        check(driver().cuStreamBeginCapture_v2(self.stream.cuda_stream, 1), "begin capture")
        return self

    def __exit__(self, et, ev, tb) -> None:
        d, captured = driver(), C.c_void_p()  # what is launched is a copy of the captured graph
        rc = d.cuStreamEndCapture(self.stream.cuda_stream, C.byref(captured))
        if et is None and not rc:
            rc = d.cuGraphInstantiateWithFlags(C.byref(self._exec), captured, 0)
        if captured:
            d.cuGraphDestroy(captured)
        if et is None:
            check(rc, "make graph")

    def launch(self) -> None:
        check(driver().cuGraphLaunch(self._exec, self.stream.cuda_stream), "launch graph")

    def close(self) -> None:
        """Frees the graph; the caller makes sure that it is not running any more."""
        check(driver().cuGraphExecDestroy(self._exec), "destroy graph")


def flush(stream: torch.cuda.Stream) -> bool:
    """Hands over to the GPU what was submitted, and raises the error if a kernel has failed.  Returns whether
    everything is done.  The driver for Windows, which WSL uses as well, may hold work back until somebody waits for it
    or asks for its state; reading memory that the GPU writes to does not count (github.com/tuan3w/qwen-warp/issues/20).
    """
    return stream.query()


def page_locked(shape, dtype: torch.dtype) -> torch.Tensor:
    """Host memory from and to which the GPU copies by itself.  With ordinary memory, a copy may wait until everything
    is done that was submitted before, and the caller with it.  PyTorch recycles a block once the copy has finished"""
    try:
        return torch.empty(shape, dtype=dtype, pin_memory=True)
    except RuntimeError:  # there is not much of it under WSL
        return torch.empty(shape, dtype=dtype)


def upload(array, into: torch.Tensor | None = None) -> torch.Tensor:
    """Host -> GPU copy on the current stream that does not wait for the GPU"""
    array = torch.from_numpy(array)
    staged = page_locked(array.shape, array.dtype).copy_(array)
    return staged.to("cuda", non_blocking=True) if into is None else into.copy_(staged, non_blocking=True)


def mapped(shape, dtype) -> tuple[torch.Tensor, int]:
    """Host-pinned tensor the GPU can write directly, and its device address."""
    t = torch.zeros(shape, dtype=dtype).pin_memory()
    p = C.c_ulonglong()
    check(driver().cuMemHostGetDevicePointer_v2(C.byref(p), t.data_ptr(), 0), "map host memory")
    return t, p.value
