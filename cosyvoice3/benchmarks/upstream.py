"""Upstream's unmodified pipeline: its speed, its speech for the quality evaluation, and tensors for the tests.  Runs in
upstream's own environment.

  upstream.py speed CHECKOUT MODEL_DIR OUT.json [--jobs JOBS.jsonl --sample 40] [--repeats 5] [--clients 4,16]
  upstream.py stages CHECKOUT MODEL_DIR OUT.json [--repeats 5]
      milliseconds per stage of a request, like stages.py
  upstream.py speak CHECKOUT MODEL_DIR OUT_DIR --jobs JOBS.jsonl [--shard 0/3] [--round 0]
  upstream.py tensors CHECKOUT MODEL_DIR GOLDEN.pt
      inputs and outputs of every stage, see CV3_GOLDEN in tests/conftest.py

Options: --vllm --trt --fp16 (as in upstream's example, not for `tensors`), --grammars DIR (local copy of the text
normaliser's grammars).

Times are those of the Python call, without a server around it; `opus` is what a server would add to encode the result
with ffmpeg.
"""

import argparse
import json
import logging
import os
import subprocess
import sys
import threading
import time

import workload

ap = argparse.ArgumentParser()
for name in ("command", "checkout", "model", "out"):
    ap.add_argument(name)
ap.add_argument("--jobs")
ap.add_argument("--sample", type=int, default=40)
ap.add_argument("--repeats", type=int, default=5)
ap.add_argument("--clients", help="for a closed loop as in service.py, with a fixed number of requests")
ap.add_argument("--shard", default="0/1")
ap.add_argument("--round", type=int, default=0)
ap.add_argument("--grammars")
for name in ("vllm", "trt", "fp16"):
    ap.add_argument(f"--{name}", action="store_true")
args = ap.parse_args()
sys.path[:0] = [args.checkout, f"{args.checkout}/third_party/Matcha-TTS"]
logging.disable(logging.INFO)

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
import torch  # noqa: E402

if args.grammars:
    import modelscope

    modelscope.snapshot_download = lambda *a, **k: args.grammars
if args.vllm:
    from cosyvoice.vllm.cosyvoice2 import CosyVoice2ForCausalLM
    from vllm import ModelRegistry

    ModelRegistry.register_model("CosyVoice2ForCausalLM", CosyVoice2ForCausalLM)
from cosyvoice.cli.cosyvoice import AutoModel  # noqa: E402


def speak(model, job: dict, seed: int) -> tuple:
    """(int16 samples, seconds)"""
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    call = {
        "zero_shot": lambda: model.inference_zero_shot(job["text"], job["prompt_text"], job["audio"], stream=False),
        "instruct": lambda: model.inference_instruct2(job["text"], job["prompt_text"], job["audio"], stream=False),
        "cross_lingual": lambda: model.inference_cross_lingual(
            workload.SYSTEM + job["text"], job["audio"], stream=False
        ),
    }[job["mode"]]
    t = time.perf_counter()
    parts = [(o["tts_speech"].numpy() * 32768).astype("int16")[0] for o in call()]
    return np.concatenate(parts), time.perf_counter() - t


def opus(pcm) -> float:
    source, target = (
        "-f s16le -ar 24000 -ac 1 -i pipe:0",
        "-c:a libopus -b:a 32k -application voip -vbr on -f ogg pipe:1",
    )
    command = f"ffmpeg -loglevel error {source} {target}".split()
    t = time.perf_counter()
    subprocess.run(command, input=pcm.tobytes(), stdout=subprocess.PIPE, check=True)
    return time.perf_counter() - t


def load(model, cases: list[dict], clients: int) -> dict:
    """16 requests, or 4 per client if that is more"""
    jobs = [c for _ in range(max(4, clients)) for c in cases if c["id"] in workload.MIX]
    lock, rows = threading.Lock(), []

    def client() -> None:
        while True:
            with lock:
                if not jobs:
                    return
                job = jobs.pop()
            pcm, seconds = speak(model, job, len(jobs))
            with lock:
                rows.append((seconds, len(pcm) / 24000))

    threads, t = [threading.Thread(target=client) for _ in range(clients)], time.perf_counter()
    for x in threads:
        x.start()
    for x in threads:
        x.join()
    wall = time.perf_counter() - t
    out = dict(
        clients=clients,
        requests=len(rows),
        wall=wall,
        audio=sum(a for _, a in rows),
        latency=sorted(s for s, _ in rows),
    )
    print(out, flush=True)
    return out


def stages(model) -> dict:
    """Means; the GPU is synchronised around each stage"""
    spent, out = {}, {}

    def watch(owner, method: str, stage: str) -> None:
        inner = getattr(owner, method)

        def call(*inputs, **named):
            torch.cuda.synchronize()
            t = time.perf_counter()
            result = inner(*inputs, **named)
            torch.cuda.synchronize()
            spent[stage] = spent.get(stage, 0.0) + 1000 * (time.perf_counter() - t)
            return result

        setattr(owner, method, call)

    for method in ("_extract_speech_feat", "_extract_speech_token", "_extract_spk_embedding"):
        watch(model.frontend, method, "features")
    for owner, method, stage in (
        (model.model, "llm_job", "tokens"),
        (model.model.flow, "inference", "mel"),
        (model.model.hift, "inference", "waveform"),
    ):
        watch(owner, method, stage)
    for job in workload.cases(args.checkout):
        spent.clear()
        audio = [len(speak(model, job, i)[0]) / 24000 for i in range(args.repeats)]
        out[job["id"]] = dict(audio=float(np.mean(audio)), **{k: v / args.repeats for k, v in spent.items()})
        print(job["id"], {k: round(v, 2) for k, v in out[job["id"]].items()}, flush=True)
    return out


def tensors(model) -> dict:
    """What every stage gets and returns for the cases of the speed benchmark, the logits of the language model for the
    tokens that it has drawn, and the noise that upstream draws once at its start"""
    llm, flow, hift = model.model.llm, model.model.flow, model.model.hift
    draw, solve, vocode, case, cases = llm.inference, flow.inference, hift.inference, {}, {}

    def keep(inputs: dict) -> dict:
        return {k: v.cpu().clone() if torch.is_tensor(v) else v for k, v in inputs.items()}

    def tokens(**inputs):
        given, made = keep(inputs), []
        for token in draw(**inputs):
            made.append(int(token))
            yield token
        case.setdefault("llm", []).append((given, made))

    def mel(**inputs):
        out = solve(**inputs)
        case.setdefault("flow", []).append((keep(inputs), out[0].cpu()))
        return out

    def wave(**inputs):
        out = vocode(**inputs)
        case.setdefault("hift", []).append((inputs["speech_feat"].cpu(), out[0].cpu()))
        return out

    llm.inference, flow.inference, hift.inference = tokens, mel, wave
    for job in workload.cases(args.checkout):
        case.clear()
        speak(model, job, 0)
        given, made = case["llm"][0]
        with torch.inference_mode():  # the same input as in llm.inference, with all tokens at once
            text = torch.cat([given["prompt_text"], given["text"]], 1).cuda()
            speech = torch.cat([given["prompt_speech_token"], torch.tensor([made])], 1).cuda()
            sos, task = (llm.speech_embedding.weight[i].reshape(1, 1, -1) for i in (llm.sos, llm.task_id))
            network = llm.llm.model.model
            x = torch.cat([sos, network.embed_tokens(text), task, llm.speech_embedding(speech)], 1)
            start = x.shape[1] - len(made) - 1
            logits = llm.llm_decoder(network(inputs_embeds=x).last_hidden_state[0, start:]).float().cpu()
        cases[job["id"]] = dict(case, tf_logits=logits, tf_start=start)
        print(f"{job['id']}: {[len(made) for _, made in case['llm']]} tokens", flush=True)
    sines = hift.m_source.l_sin_gen.sine_waves[:, : 90 * 24000]
    return dict(cases=cases, rand_noise=flow.decoder.rand_noise.cpu(), sine_noise=sines.cpu().clone())


def main() -> None:
    model = AutoModel(
        model_dir=args.model,
        **{k: True for k, on in (("load_vllm", args.vllm), ("load_trt", args.trt), ("fp16", args.fp16)) if on},
    )
    cases = workload.cases(args.checkout)
    for job in cases[:4]:  # warm-up
        speak(model, job, 0)
    if args.command == "speak":
        part, parts = map(int, args.shard.split("/"))
        os.makedirs(args.out, exist_ok=True)
        for job in workload.jobs(args.jobs)[part::parts]:
            path = f"{args.out}/{job['id']}.{args.round}.wav"
            if not os.path.exists(path):
                pcm, _ = speak(model, job, job["seed"] + 100000 * args.round)
                sf.write(path + ".tmp", pcm, 24000, format="WAV")
                os.replace(path + ".tmp", path)
        return
    if args.command == "tensors":
        torch.save(tensors(model), args.out)
        return
    if args.command == "stages":
        with open(args.out, "w") as f:
            json.dump(stages(model), f, indent=1)
        return
    result = {
        "vllm": args.vllm,
        "trt": args.trt,
        "fp16": args.fp16,
        "torch": torch.__version__,
        "gpu": torch.cuda.get_device_name(),
        "latency": [],
    }
    work = cases * args.repeats + (workload.sample(args.jobs, args.sample) if args.jobs else [])
    for i, job in enumerate(work):
        pcm, seconds = speak(model, job, i)
        result["latency"].append(
            dict(id=job["id"], seconds=round(seconds, 5), audio=len(pcm) / 24000, opus=round(opus(pcm), 5))
        )
        print(result["latency"][-1], flush=True)
    if args.clients:
        result["load"] = [load(model, cases, int(n)) for n in args.clients.split(",")]
    result["peak_memory_gib"] = (torch.cuda.mem_get_info()[1] - torch.cuda.mem_get_info()[0]) / 2**30
    with open(args.out, "w") as f:
        json.dump(result, f, indent=1)


if __name__ == "__main__":
    main()
