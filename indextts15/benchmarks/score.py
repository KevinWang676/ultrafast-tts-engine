"""Scores synthesised speech with models that are no part of IndexTTS:

  score.py {asr|speaker|mos} JOBS.jsonl MODELS OUT.json WAV_DIR... [--media MEDIA]

  asr      Paraformer-large (Chinese) and Whisper-large-v3 (English): edit distance to the text, in characters or words
  speaker  ERes2NetV2: cosine similarity of the voice to the recording; for a fusion, to the mean of the recordings
  mos      DNSMOS P.835 (overall), DNSMOS P.808 and UTMOS22: predicted mean opinion scores

The three parts are independent of each other and can run at the same time.  WAV files are called {job id}.{round}.wav.
All systems belong into the same run: what Paraformer hears depends a little on which clips it gets together.
MEDIA is the directory to which the paths of the recordings in JOBS.jsonl are relative.
MODELS holds the ModelScope snapshots of the first three models, sig_bak_ovr.onnx and model_v8.onnx of Microsoft's DNS
challenge, a checkout of github.com/tarepan/SpeechMOS and its weights as utmos22.pt.  The program needs nothing of the
engine, but the packages funasr, librosa, modelscope, onnxruntime, soundfile, transformers and zhconv.
"""

import argparse
import glob
import json
import os
import re

import librosa
import numpy as np
import soundfile as sf
import torch


def snapshot(models: str, name: str) -> str:
    return glob.glob(f"{models}/models/{name.replace('/', '--')}/snapshots/*")[0]


def read(path: str) -> np.ndarray:
    x, rate = sf.read(path, dtype="float32")
    return librosa.resample(x, orig_sr=rate, target_sr=16000) if rate != 16000 else x


def distance(ref: list, hyp: list) -> int:
    row = np.arange(len(hyp) + 1)
    for i, r in enumerate(ref, 1):
        cost = np.minimum(row[1:] + 1, row[:-1] + np.array([r != h for h in hyp], dtype=np.int64)) if hyp else row[1:]
        new = np.empty_like(row)
        new[0] = i
        for j, c in enumerate(cost, 1):
            new[j] = min(c, new[j - 1] + 1)
        row = new
    return int(row[-1])


def asr(jobs: dict, files: list[str], models: str) -> dict:
    out = {}
    zh, en = ([f for f in files if jobs[key(f)]["lang"] == lang] for lang in ("zh", "en"))
    if zh:
        import zhconv
        from funasr import AutoModel

        model = AutoModel(
            model=snapshot(models, "iic/speech_paraformer-large_asr_nat-zh-cn-16k-common-vocab8404-pytorch"),
            disable_update=True,
            disable_pbar=True,
        )

        def units(t):
            return re.findall(r"[\u4e00-\u9fff]|[a-z0-9]+", zhconv.convert(t.lower(), "zh-cn"))

        for i in range(0, len(zh), 32):
            for f, r in zip(zh[i : i + 32], model.generate(input=[read(f) for f in zh[i : i + 32]], batch_size=32)):
                ref, hyp = units(jobs[key(f)]["text"]), units(r["text"])
                out[f] = dict(errors=distance(ref, hyp), length=len(ref), heard=r["text"])
        del model
    if en:
        from transformers import WhisperForConditionalGeneration, WhisperProcessor

        path = snapshot(models, "openai-mirror/whisper-large-v3")
        proc = WhisperProcessor.from_pretrained(path)
        model = WhisperForConditionalGeneration.from_pretrained(path, torch_dtype=torch.float16).cuda().eval()

        def units(t):
            return proc.tokenizer.normalize(t).split()

        audio = {f: read(f) for f in en}
        short, long = [f for f in en if len(audio[f]) <= 30 * 16000], [f for f in en if len(audio[f]) > 30 * 16000]
        short.sort(key=lambda f: len(audio[f]))
        for group in [short[i : i + 24] for i in range(0, len(short), 24)] + [[f] for f in long]:
            many = len(audio[group[0]]) > 30 * 16000
            x = proc(
                [audio[f] for f in group],
                sampling_rate=16000,
                return_tensors="pt",
                return_attention_mask=True,
                **(dict(truncation=False, padding="longest") if many else {}),
            )
            with torch.inference_mode():
                ids = model.generate(
                    x.input_features.cuda().half(),
                    attention_mask=x.attention_mask.cuda(),
                    language="en",
                    task="transcribe",
                    return_timestamps=many,
                )
            for f, text in zip(group, proc.batch_decode(ids, skip_special_tokens=True)):
                ref, hyp = units(jobs[key(f)]["text"]), units(text)
                out[f] = dict(errors=distance(ref, hyp), length=len(ref), heard=text)
    return out


def speaker(jobs: dict, files: list[str], models: str) -> dict:
    from modelscope.pipelines import pipeline

    model = pipeline(task="speaker-verification", model=snapshot(models, "iic/speech_eres2netv2_sv_zh-cn_16k-common"))
    voices = {}

    def embed(path: str) -> np.ndarray:
        x = read(path)
        with torch.inference_mode():
            e = np.asarray(model([x, x], output_emb=True)["embs"][0], dtype=np.float64)
        return e / np.linalg.norm(e)

    out = {}
    for f in files:
        refs = jobs[key(f)]["audio"]
        for ref in refs:
            if ref not in voices:
                voices[ref] = embed(ref)
        mean = sum(voices[ref] for ref in refs)
        out[f] = dict(similarity=float(embed(f) @ mean / np.linalg.norm(mean)))
        torch.cuda.empty_cache()  # every clip has another length, and the parts share the card
    return out


def mos(jobs: dict, files: list[str], models: str) -> dict:
    import onnxruntime as ort

    opt = ort.SessionOptions()
    opt.intra_op_num_threads = int(os.environ.get("OMP_NUM_THREADS", 4))
    p835, p808 = (
        ort.InferenceSession(f"{models}/{n}.onnx", opt, providers=["CPUExecutionProvider"])
        for n in ("sig_bak_ovr", "model_v8")
    )
    utmos = torch.hub.load(f"{models}/SpeechMOS", "utmos22_strong", source="local", pretrained=False)
    utmos.load_state_dict(torch.load(f"{models}/utmos22.pt", map_location="cpu", weights_only=True))
    utmos = utmos.cuda().eval()
    overall, size, out = np.poly1d([-0.06766283, 1.11546468, 0.04602535]), int(9.01 * 16000), {}
    for f in files:
        x = read(f)
        with torch.inference_mode():
            u = float(utmos(torch.from_numpy(x)[None].cuda(), 16000)[0])
        long = np.concatenate([x] * (size // len(x) + 1)) if len(x) < size else x  # as in Microsoft's dnsmos_local.py
        a, b = [], []
        for i in range(int(len(long) / 16000 - 9.01) + 1):
            part = long[i * 16000 : i * 16000 + size]
            if len(part) < size:
                continue
            a.append(overall(p835.run(None, {"input_1": part[None]})[0][0][2]))
            mel = librosa.feature.melspectrogram(y=part[:-160], sr=16000, n_fft=321, hop_length=160, n_mels=120)
            b.append(
                p808.run(
                    None, {"input_1": ((librosa.power_to_db(mel, ref=np.max) + 40) / 40).T[None].astype(np.float32)}
                )[0][0][0]
            )
        out[f] = dict(
            dnsmos=float(np.mean(a)),
            p808=float(np.mean(b)),
            utmos=u,
            seconds=len(x) / 16000,
        )
        torch.cuda.empty_cache()
    return out


def key(path: str) -> str:
    return os.path.basename(path).rsplit(".", 2)[0]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("part", choices=("asr", "speaker", "mos"))
    for name in ("jobs", "models", "out"):
        ap.add_argument(name)
    ap.add_argument("folders", nargs="+", metavar="WAV_DIR")
    ap.add_argument("--media", default="")
    args = ap.parse_args()
    with open(args.jobs, encoding="utf-8") as fh:
        jobs = {j["id"]: j for j in map(json.loads, fh)}
    for job in jobs.values():
        job["audio"] = [os.path.join(args.media, path) for path in job["audio"]]
    result = {
        d: {
            os.path.basename(f): v
            for f, v in {"asr": asr, "speaker": speaker, "mos": mos}[args.part](
                jobs, sorted(glob.glob(f"{d}/*.wav")), args.models
            ).items()
        }
        for d in args.folders
    }
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(result, fh, ensure_ascii=False, indent=0)
