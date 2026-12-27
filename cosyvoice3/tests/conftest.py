"""Equivalence tests against the unmodified upstream implementation.  Tests that need something that is not there are
skipped.

CV3_MODEL          the published model; upstream also needs the files that deploy/install.sh leaves out
CV3_ASSETS         directory with the grammars, the draft network and the rounding; default: assets/
CV3_PROMPTS        recordings, separated by colons
CV3_UPSTREAM       checkout of upstream, see upstream.py
CV3_UPSTREAM_DEPS  directory with the packages that it needs in addition
CV3_GOLDEN         inputs and outputs of upstream's stages; several files are separated by colons

All of it can be prepared like this.  UPSTREAM_ENV is the environment that upstream's README describes; the hashes are
the versions with which the engine was compared.

    git clone --recursive https://github.com/QwenAudio/CosyVoice.git UPSTREAM
    git -C UPSTREAM checkout --recurse-submodules 06becc8476ae40d1cb9afe8143e7311e650a301c
    .venv/bin/python -c "from huggingface_hub import snapshot_download as get; get(
        'FunAudioLLM/Fun-CosyVoice3-0.5B-2512', revision='29e01c4e8d000f4bcd70751be16fa94bf3d85a18', local_dir='MODEL')"
    UPSTREAM_ENV/bin/python benchmarks/upstream.py tensors UPSTREAM MODEL golden.pt
    export CV3_MODEL=MODEL CV3_GOLDEN=golden.pt CV3_UPSTREAM=UPSTREAM
    export CV3_UPSTREAM_DEPS=...    # see requirements-upstream.txt
    export CV3_PROMPTS=UPSTREAM/asset/zero_shot_prompt.wav:UPSTREAM/asset/cross_lingual_prompt.wav
"""

import os
import sys
from pathlib import Path

os.environ.setdefault("NUMPY_MADVISE_HUGEPAGE", "0")  # see deploy/run.sh; NumPy reads it when it is imported

import pytest  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
MODEL = os.environ.get("CV3_MODEL", "")
ASSETS = os.environ.get("CV3_ASSETS") or str(Path(__file__).resolve().parents[1] / "assets")
GOLDEN = [p for p in os.environ.get("CV3_GOLDEN", "").split(":") if p]


def load_golden() -> dict:
    out = {}
    for p in GOLDEN:
        g = torch.load(p, map_location="cpu", weights_only=False, mmap=True)
        out.setdefault("cases", {}).update(g.pop("cases"))
        out.update(g)
    return out


@pytest.fixture(scope="session")
def golden():
    if not (MODEL and GOLDEN and torch.cuda.is_available()):
        pytest.skip("needs CV3_MODEL, CV3_GOLDEN and a GPU")
    return load_golden()


@pytest.fixture(scope="session")
def weights():
    if not MODEL:
        pytest.skip("needs CV3_MODEL")
    return lambda name: torch.load(f"{MODEL}/{name}.pt", map_location="cpu", weights_only=True, mmap=True)


@pytest.fixture(scope="session")
def noise():
    from cv3.noise import reference_noise

    return reference_noise()


@pytest.fixture(scope="session")
def reference():
    """Upstream's flow and vocoder modules in this process."""
    from . import upstream

    if not (MODEL and upstream.ROOT and torch.cuda.is_available()):
        pytest.skip("needs CV3_MODEL, CV3_UPSTREAM and a GPU")
    return upstream.load(MODEL)
