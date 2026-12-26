"""Why the engine submits everything to one stream: python benchmarks/shared_gpu.py [SECONDS] [PROCESSES]

Several processes share the card.  Each of them launches a graph of tiny kernels and multiplies matrices, again and
again, all with PyTorch's own functions.  If the products run on a second stream, next to the graph, processes die of an
"illegal memory access" (an MMU fault, Xid 31).  If they follow the graph on the same stream, all is well.
"""

import subprocess
import sys
import time

import torch


def work(seconds: float, beside: bool) -> None:
    first, second = torch.cuda.Stream(), torch.cuda.Stream()
    x, a = torch.zeros(2048, device="cuda"), torch.randn(1024, 1024, device="cuda") / 1024
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=first):
        for _ in range(4000):
            x.add_(1)
    end = time.time() + seconds
    while time.time() < end:
        for _ in range(4):
            with torch.cuda.stream(first):
                graph.replay()
            with torch.cuda.stream(second if beside else first):
                for _ in range(200):
                    a @ a
        first.synchronize()
        second.synchronize()


def failures(seconds: float, processes: int, how: str) -> int:
    command = [sys.executable, __file__, str(seconds), str(processes), how]
    running = [subprocess.Popen(command, stderr=subprocess.PIPE, text=True) for _ in range(processes)]
    errors = [p.communicate()[1] for p in running]
    failed = [e for p, e in zip(running, errors) if p.returncode]
    if unexpected := [e for e in failed if "illegal memory access" not in e]:
        sys.exit(unexpected[0])
    return len(failed)


if __name__ == "__main__":
    seconds, processes = float(sys.argv[1]) if len(sys.argv) > 1 else 60, int(sys.argv[2]) if len(sys.argv) > 2 else 8
    if len(sys.argv) > 3:
        work(seconds, sys.argv[3] == "beside")
    else:
        print(f"{torch.cuda.get_device_name()}, PyTorch {torch.__version__}, {processes} processes, {seconds:g} s each")
        for how, where in (("beside", "next to the graph"), ("behind", "on the same stream")):
            print(f"products {where}: {failures(seconds, processes, how)} processes failed", flush=True)
