"""Milliseconds per stage of the engine, for one request at a time: the counterpart of `upstream.py stages`.

  stages.py MODEL_DIR CHECKOUT OUT.json [--repeats 15]

The GPU is synchronised around each stage.  Medians; the voice is new every time, and of another length.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import workload

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cv3.engine import Engine  # noqa: E402
from cv3.prompt import decode_audio  # noqa: E402


def timed(work) -> tuple:
    """(result, milliseconds)"""
    torch.cuda.synchronize()
    t = time.perf_counter()
    out = work()
    torch.cuda.synchronize()
    return out, 1000 * (time.perf_counter() - t)


def measure(engine: Engine, job: dict, seed: int) -> dict[str, float]:
    recording, rate = decode_audio(Path(job["audio"]).read_bytes())
    noise = np.random.default_rng().normal(0, 1e-4, np.random.default_rng().integers(1, rate // 2))
    solve, solved = engine.flow.solve, []
    engine.flow.solve = lambda items: (solved.append(items), solve(items))[1]
    before = int(engine.lm.passes[0]), engine.counters["speech_tokens"]
    request = engine.submit(job["text"], Path(job["audio"]).read_bytes(), prompt_text=job["prompt_text"], seed=seed)
    samples = request.future.result(60)
    engine.flow.solve = solve
    out = dict(
        audio=len(samples) / 24000,
        tokens=1000 * (request.times["spoken"] - request.times["admit"]),
        tokens_per_pass=(engine.counters["speech_tokens"] - before[1]) / (int(engine.lm.passes[0]) - before[0]),
        mel=0.0,
        waveform=0.0,
    )
    # The other stages once more by themselves, on the stream of the engine, which is idle now.
    with torch.inference_mode(), torch.cuda.stream(engine.stream):
        voice = np.concatenate([recording, noise]).astype(np.float32)
        out["features"] = timed(lambda: engine.encoder(voice, rate))[1]
        for items in solved:
            mels, ms = timed(lambda items=items: engine.flow.solve(items))
            out["mel"] += ms
            for group in engine.vocoder.batches([len(m) for m in mels]):
                out["waveform"] += timed(lambda mels=mels, group=group: engine.vocoder([mels[k] for k in group]))[1]
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model")
    ap.add_argument("checkout")
    ap.add_argument("out")
    ap.add_argument("--repeats", type=int, default=15)
    args = ap.parse_args()
    sys.setswitchinterval(5e-4)  # like cv3.server
    engine, result = Engine(args.model, str(ROOT / "assets")), {}
    for job in workload.cases(args.checkout):
        rows = [measure(engine, job, i) for i in range(args.repeats + 2)][2:]  # the first two do not count
        result[job["id"]] = {k: float(np.median([r[k] for r in rows])) for k in rows[0]}
        print(job["id"], {k: round(v, 2) for k, v in result[job["id"]].items()}, flush=True)
    engine.close()
    with open(args.out, "w") as f:
        json.dump(result, f, indent=1)


if __name__ == "__main__":
    main()
