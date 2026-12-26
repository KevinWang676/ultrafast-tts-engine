"""The unmodified upstream modules, loaded next to the engine so both run in one process on the same library versions.

CV3_UPSTREAM       checkout of github.com/QwenAudio/CosyVoice (with third_party/Matcha-TTS)
CV3_UPSTREAM_DEPS  directory with the packages that it needs in addition, see requirements-upstream.txt
"""

import contextlib
import os
import sys

import torch

ROOT = os.environ.get("CV3_UPSTREAM", "")


@contextlib.contextmanager
def exact_fp32():
    """Upstream leaves TF32 on (its default for convolutions); as a reference it has to be plain fp32."""
    old = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = old


def import_path() -> None:
    for p in (os.environ.get("CV3_UPSTREAM_DEPS", ""), f"{ROOT}/third_party/Matcha-TTS", ROOT):
        if p and p not in sys.path:
            sys.path.append(p)  # after the engine's own packages


def load(model_dir: str) -> dict:
    """{'flow': module, 'hift': module} with weights, on the GPU, exactly as cosyvoice.cli builds them."""
    import_path()
    from hyperpyyaml import load_hyperpyyaml

    with open(f"{model_dir}/cosyvoice3.yaml") as f:
        models = f.read().split("# gan related module")[0]  # what follows configures training
    conf = load_hyperpyyaml(models, overrides={"llm": None, "qwen_pretrain_path": ""})
    flow, hift = conf["flow"], conf["hift"]
    flow.load_state_dict(torch.load(f"{model_dir}/flow.pt", map_location="cpu", weights_only=True), strict=True)
    sd = {
        k.replace("generator.", ""): v
        for k, v in torch.load(f"{model_dir}/hift.pt", map_location="cpu", weights_only=True).items()
    }
    hift.load_state_dict(sd, strict=True)
    return {"flow": flow.cuda().eval(), "hift": hift.cuda().eval(), "conf": conf}


@torch.inference_mode()
def mel(flow, token, prompt_mel, speaker, autocast: bool = False) -> torch.Tensor:
    """Flow stage as called by CosyVoice3Model.tts(stream=False): token = prompt + generated [n], prompt_mel [2p, 80],
    speaker [192] -> [frames, 80]."""
    p = len(prompt_mel) // 2

    def n(k):
        return torch.tensor([k], dtype=torch.int32, device="cuda")

    with exact_fp32(), torch.amp.autocast("cuda", enabled=autocast):
        out, _ = flow.inference(
            token=token[None, p:],
            token_len=n(len(token) - p),
            prompt_token=token[None, :p],
            prompt_token_len=n(p),
            prompt_feat=prompt_mel[None],
            prompt_feat_len=n(len(prompt_mel)),
            embedding=speaker[None],
            streaming=False,
            finalize=True,
        )
    return out[0].T


@torch.inference_mode()
def wave(hift, mel: torch.Tensor) -> torch.Tensor:
    """[frames, 80] -> [samples]"""
    with exact_fp32():
        return hift.inference(speech_feat=mel.T[None], finalize=True)[0][0]
