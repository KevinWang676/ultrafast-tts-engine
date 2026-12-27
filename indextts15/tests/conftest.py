"""Tests that need something that is not there are skipped.  Those of the service, of the encoders and of the downloads
need nothing but the packages of requirements.txt and requirements-dev.txt.

INDEXTTS_MODEL_DIR      the published model; default: models/IndexTTS-1.5
INDEXTTS_ASSETS_DIR     draft network and rounding; default: assets
INDEXTTS_UPSTREAM       checkout of upstream's master branch: for its text front end, and its recordings
INDEXTTS_GOLDEN         what version 1.0 of upstream computes for the requests of the speed benchmark, see upstream.py
INDEXTTS_GOLDEN_MASTER  the same of its master branch

The two environments are those that upstream's README describes for its versions:

    git clone https://github.com/Ksuriuri/index-tts-vllm.git MASTER
    git -C MASTER worktree add ../ONE IndexTTS-vLLM-1.0
    VLLM_USE_V1=0 ONE_ENV/bin/python tests/upstream.py ONE MASTER MODEL golden.pt
    export INDEXTTS_UPSTREAM=MASTER INDEXTTS_GOLDEN=golden.pt
"""

import os
import sys
from pathlib import Path
from typing import NamedTuple

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
MODEL = os.environ.get("INDEXTTS_MODEL_DIR") or str(ROOT / "models" / "IndexTTS-1.5")
ASSETS = os.environ.get("INDEXTTS_ASSETS_DIR") or str(ROOT / "assets")
UPSTREAM = os.environ.get("INDEXTTS_UPSTREAM", "")
GOLDEN = {"1.0": os.environ.get("INDEXTTS_GOLDEN", ""), "master": os.environ.get("INDEXTTS_GOLDEN_MASTER", "")}


def level(a: torch.Tensor, b: torch.Tensor) -> float:
    """Power of a - b relative to that of b, in dB"""
    a, b = a.double().flatten(), b.double().flatten().to(a.device)
    return 10 * torch.log10((a - b).square().sum().clamp_min(1e-300) / b.square().sum()).item()


def recording(path: str):
    """What the engine takes for a recording"""
    from itts import audio

    return path, lambda: audio.decode(Path(path).read_bytes())


@pytest.fixture(scope="session")
def checkpoint():
    """The published weights: of the language model, and of the vocoder"""
    if not (torch.cuda.is_available() and os.path.exists(f"{MODEL}/gpt.pth")):
        pytest.skip("needs a GPU and INDEXTTS_MODEL_DIR")
    gpt, vocoder = (
        torch.load(f"{MODEL}/{n}.pth", map_location="cpu", mmap=True, weights_only=True)
        for n in ("gpt", "bigvgan_generator")
    )
    return gpt.get("model", gpt), vocoder.get("generator", vocoder)


@pytest.fixture(scope="session")
def assets(checkpoint):
    """Rounding of the language model's weights, and the draft network"""
    return tuple(
        torch.load(f"{ASSETS}/{n}.pt", map_location="cpu", mmap=True, weights_only=True) for n in ("rounding", "draft")
    )


def upstream_results(version: str) -> list[dict]:
    if not GOLDEN[version]:
        pytest.skip(f"needs the results of version {version} of upstream")
    return torch.load(GOLDEN[version], map_location="cpu", weights_only=False)


@pytest.fixture(scope="session")
def golden():
    return upstream_results("1.0")


@pytest.fixture(scope="session")
def front_end():
    from itts import cuda
    from itts.text import TextFrontEnd

    if not os.path.exists(f"{MODEL}/bpe.model"):
        pytest.skip("needs INDEXTTS_MODEL_DIR")
    return TextFrontEnd(f"{MODEL}/bpe.model", cuda.cache_dir() / "grammars")


class Sentence(NamedTuple):
    """One sentence of upstream's results"""

    case: str
    conditions: torch.Tensor  # of the voice, or the mean of those that are fused
    ids: list[int]
    tokens: list[int]
    seed: int


def divided(results: list[dict], front_end) -> list[Sentence]:
    out = []
    for job in results:
        ids = front_end(job["text"])
        assert len(ids) == len(job["tokens"]) and len(job["cond"]) == len(job["refs"])
        conditions = (sum(c.reshape(32, 1280) for c in job["cond"]) / len(job["refs"])).cuda()
        out += [
            Sentence(job["id"], conditions, i, [int(x) for x in t], job["seed"]) for i, t in zip(ids, job["tokens"])
        ]
    return out


@pytest.fixture(scope="session")
def sentences(golden, front_end):
    return divided(golden, front_end)


@pytest.fixture(scope="session")
def rounded(checkpoint, assets):
    """The language model as the kernel reads it, and {name: matrix} with the values that it computes with"""
    from itts.engine import calibrated
    from itts.lm import arrange

    real: dict = {}
    with torch.inference_mode():
        return arrange(checkpoint[0], calibrated(checkpoint[0], assets[0]), real), real


@pytest.fixture(scope="session")
def engine(checkpoint, assets):
    from itts.engine import Engine

    e = Engine(MODEL, ASSETS)
    yield e
    e.close()
