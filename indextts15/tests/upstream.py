"""Runs upstream's own pipeline in its environment and keeps what every stage computes: upstream.py CHECKOUT MEDIA
MODEL_DIR OUT.pt

For the requests of the speed benchmark, each with three recordings.  Those are in MEDIA, a checkout of the master
branch.  The file is for the tests, see conftest.py."""

import asyncio
import inspect
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
import workload  # noqa: E402

if len(sys.argv) != 5:
    sys.exit(__doc__)
checkout, media, model, out = map(os.path.abspath, sys.argv[1:])
os.chdir(checkout)
sys.path.insert(0, checkout)


async def run() -> None:
    import torch
    from indextts.infer_vllm import IndexTTS

    options = dict(model_dir=model, gpu_memory_utilization=0.1)
    if "cfg_path" in inspect.signature(IndexTTS.__init__).parameters:
        options["cfg_path"] = f"{model}/config.yaml"
    tts = IndexTTS(**options)
    kept: dict[str, list] = {}

    def keep(owner, method: str, name: str) -> None:
        inner = getattr(owner, method)

        def call(*args, **named):
            result = inner(*args, **named)
            first = result[0] if isinstance(result, tuple) else result
            kept.setdefault(name, []).append(first.detach().float().cpu())
            return result

        setattr(owner, method, call)

    generate = tts.gpt.llm.generate

    async def tokens(*args, **named):
        async for output in generate(*args, **named):
            yield output
        kept.setdefault("tokens", []).append(list(output.outputs[0].token_ids))

    tts.gpt.llm.generate = tokens
    for owner, method, name in (
        (tts.gpt, "get_conditioning", "cond"),
        (tts.gpt, "forward", "latent"),
        (tts.bigvgan, "forward", "wave"),
        (tts.bigvgan.speaker_encoder, "forward", "speaker"),
    ):
        keep(owner, method, name)
    result = []
    for case in workload.CASES:
        for number in range(3):
            job = workload.request(case, number)
            kept.clear()
            job["refs"] = [os.path.join(media, p) for p in job.pop("audio")]
            _, wav = await tts.infer(job["refs"], job["text"], seed=job["seed"])
            result.append(job | {"wav": torch.from_numpy(wav.copy())} | {k: list(v) for k, v in kept.items()})
            print(case, number, [len(t) for t in kept["tokens"]], flush=True)
    torch.save(result, out)
    os._exit(0)


if __name__ == "__main__":
    asyncio.run(run())
