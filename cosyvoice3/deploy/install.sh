#!/bin/bash
# Fetches and prepares everything the service needs.  Can be run again at any time.
#
#   deploy/install.sh [MODEL_DIR]      default: models/Fun-CosyVoice3-0.5B-2512
#
#   assets/     draft network, rounding of the weights, grammars (113 MB), from the release on GitHub
#   MODEL_DIR   the published model (4.4 GB), from Hugging Face
#   .venv/      Python environment (7.6 GB, of which 4.2 GB have to be downloaded), from PyPI
#
# Nothing that is there already is downloaded again, so files can also be copied from another computer.  All of them are
# compared with the checksums of the version that was tested.  Environment variables:
#
#   PYTHON=...         interpreter of Python 3.11, if it is not called python3.11
#   HF_ENDPOINT=...    mirror of Hugging Face
#   RELEASE_URL=...    mirror of the release
#   PIP_INDEX_URL=...  mirror of PyPI; pip knows more of them
set -euo pipefail
[ $# = 0 ] || model=$(realpath -m -- "$1")
cd "$(dirname "$(realpath "$0")")/.."

release=${RELEASE_URL:-https://github.com/KevinWang676/ultrafast-tts-engine/releases/download/cosyvoice3-v1.0.0}
archive=cosyvoice3-assets.tar
archive_sum=5f47d2fabd90a29d9d282a3525be174266104bf0f8e1e1fbf7a2053b5cf8dc8f
revision=29e01c4e8d000f4bcd70751be16fa94bf3d85a18
published=${HF_ENDPOINT:-https://huggingface.co}/FunAudioLLM/Fun-CosyVoice3-0.5B-2512/resolve/$revision
model=${model:-models/Fun-CosyVoice3-0.5B-2512}

fail() {
    echo "$*" >&2
    exit 1
}

is_good() { # SHA256 FILE
    [ -f "$2" ] && echo "$1  $2" | sha256sum --status -c -
}

need() { # SHA256 FILE URL: downloads the file if it is not there
    if [ -e "$2" ]; then
        is_good "$1" "$2" || fail "$2 is damaged or not the version that was tested.  Move it away to have it downloaded."
        return
    fi
    mkdir -p "$(dirname "$2")"
    if ! is_good "$1" "$2.part"; then
        echo "downloading $2"
        for attempt in 1 2 3 4 5; do # each one continues where the last one has stopped
            curl -fL --connect-timeout 20 --speed-limit 1000 --speed-time 30 -C - -o "$2.part" "$3" && break
            [ $attempt -lt 5 ] || fail "cannot download $3.  Try again to continue, or delete $2.part to start over."
            sleep 2
        done
        is_good "$1" "$2.part" || { rm "$2.part" && fail "$3 is not the file that was tested."; }
    fi
    mv "$2.part" "$2"
}

if ! .venv/bin/python -m pip --version &>/dev/null; then # first of all, because this is what most often goes wrong
    echo "making the Python environment"
    python=${PYTHON:-python3.11}
    if ! { "$python" -c 'import sys; sys.exit(sys.version_info[:2] != (3, 11))' && "$python" -m venv --clear .venv; }; then
        fail "$python is not a Python 3.11 that can make virtual environments.  README.md says how to get one."
    fi
fi
if [ ! -d assets ]; then
    [ -e "$archive" ] && brought=yes || brought=no
    need "$archive_sum" "$archive" "$release/$archive"
    rm -rf assets.part
    mkdir assets.part
    tar -xf "$archive" -C assets.part --strip-components=1
    mv assets.part assets # only now, because the next run takes what is there for complete
    [ "$brought" = yes ] || rm "$archive"
fi
while read -r sum file; do
    is_good "$sum" "assets/$file" || fail "assets/$file is missing or damaged.  Delete assets/ to have it downloaded again."
done <deploy/SHA256SUMS.assets
while read -r sum file; do
    need "$sum" "$model/$file" "$published/$file"
done <deploy/SHA256SUMS.model

echo "installing the Python packages; the first time that is a download of 4.2 GB, without any output"
for attempt in 1 2 3 4 5; do
    status=0
    .venv/bin/python -m pip install --disable-pip-version-check --timeout 60 -q -r requirements.txt -c constraints.txt ||
        status=$?
    [ $status != 0 ] || break
    # 2 is an error that pip does not expect, such as a download that breaks off.  Its cache keeps the complete ones.
    { [ $status = 2 ] && [ $attempt -lt 5 ]; } || fail "cannot install the Python packages.  Try again to continue."
    echo "attempt $attempt of 5 failed; the next one only downloads what is still missing"
done
.venv/bin/python - <<'PY'
import torch

assert torch.cuda.is_available(), "PyTorch does not see a GPU"
free, total = torch.cuda.mem_get_info()
print(f"{torch.cuda.get_device_name()}: {free / 2**30:.1f} of {total / 2**30:.1f} GiB free, CUDA {torch.version.cuda}")
PY
echo "installation complete"
[ $# = 0 ] || echo "start the service with COSYVOICE_MODEL_DIR=$model"
