#!/bin/bash
# Fetches and prepares everything the service needs.  Can be run again at any time.
#
#   deploy/install.sh [MODEL_DIR]      default: models/IndexTTS-1.5
#
#   assets/     draft network and rounding of the weights (122 MB), from the release on GitHub
#   MODEL_DIR   the published model.  The directory that upstream's engine uses is fine; from it, only gpt.pth,
#               bigvgan_generator.pth and bpe.model are read.  What is missing is downloaded from Hugging Face (1.7 GB)
#   .venv/      Python environment (8 GB, of which 4.2 GB have to be downloaded), from PyPI
#
# Nothing that is there already is downloaded again, so files can also be copied from another computer.  All of them are
# compared with the checksums of the version that was tested.  Environment variables:
#
#   PYTHON=...           interpreter of Python 3.11 or 3.12, if it is not called python3.11 or python3.12
#   UPSTREAM_PYTHON=...  interpreter with which upstream's engine runs on this computer.  The packages that write out
#                        numbers and dates and divide the text into tokens are then installed in the versions it has, so
#                        that texts are read as before.  Later runs keep to these versions, until upstream.txt is
#                        deleted.
#   HF_ENDPOINT=...      mirror of Hugging Face
#   RELEASE_URL=...      mirror of the release
#   PIP_INDEX_URL=...    mirror of PyPI; pip knows more of them
set -euo pipefail
[ $# = 0 ] || model=$(realpath -m -- "$1")
cd "$(dirname "$(realpath "$0")")/.."

release=${RELEASE_URL:-https://github.com/KevinWang676/ultrafast-tts-engine/releases/download/indextts15-v1.0.0}
archive=indextts15-assets.tar
archive_sum=2e00a4f94f96050e6d1cc624f2986d26773e87d420e953da4116ae188538ecdd
revision=25851a6036dfd3095bb70fb3c8f49217104672c3
published=${HF_ENDPOINT:-https://huggingface.co}/IndexTeam/IndexTTS-1.5/resolve/$revision
model=${model:-models/IndexTTS-1.5}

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

make_environment() { # PYTHON...: with the first one that can do it
    for python; do
        command -v "$python" >/dev/null || continue
        "$python" -c 'import sys; sys.exit(sys.version_info[:2] not in ((3, 11), (3, 12)))' || continue
        ! "$python" -m venv --clear .venv || return 0
    done
    fail "none of these is a Python 3.11 or 3.12 that can make virtual environments: $*.  README.md says how to get one."
}

if ! .venv/bin/python -m pip --version &>/dev/null; then # first of all, because this is what most often goes wrong
    echo "making the Python environment"
    if [ -n "${PYTHON:-}" ]; then make_environment "$PYTHON"; else make_environment python3.11 python3.12; fi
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

packages=.venv/requirements.txt versions=.venv/constraints.txt upstream=upstream.txt
if [ -n "${UPSTREAM_PYTHON:-}" ]; then
    "$UPSTREAM_PYTHON" - >$upstream.part <<'PY'
from importlib.metadata import version

for name in ("sentencepiece", "WeTextProcessing", "pynini"):
    print(f"{name}=={version(name)}")
PY
    mv $upstream.part $upstream
fi
cp requirements.txt $packages
cp constraints.txt $versions
if [ -e $upstream ]; then
    while read -r line; do
        sed -i "s/^${line%%==*}==.*/$line/I" $packages $versions
    done <$upstream
    echo "the packages that read the texts, in the versions of upstream ($PWD/$upstream):"
else
    echo "the packages that read the texts:"
fi
grep -iE '^(sentencepiece|wetextprocessing|pynini)==' $packages
echo "installing the Python packages; the first time that is a download of 4.2 GB, without any output"
for attempt in 1 2 3 4 5; do
    status=0
    .venv/bin/python -m pip install --disable-pip-version-check --timeout 60 -q -r $packages -c $versions || status=$?
    [ $status != 0 ] || break
    # 2 is an error that pip does not expect, such as a download that breaks off.  Its cache keeps the complete ones.
    { [ $status = 2 ] && [ $attempt -lt 5 ]; } || fail "cannot install the Python packages.  Try again to continue."
    echo "attempt $attempt of 5 failed; the next one only downloads what is still missing"
done
.venv/bin/python - <<'PY'
import torch

import itts.server  # if a package is missing, this says so now

assert torch.cuda.is_available(), "PyTorch does not see a GPU"
free, total = torch.cuda.mem_get_info()
print(f"{torch.cuda.get_device_name()}: {free / 2**30:.1f} of {total / 2**30:.1f} GiB free, CUDA {torch.version.cuda}")
if (units := torch.cuda.get_device_properties(0).multi_processor_count) < 128:
    raise SystemExit(f"the engine needs a GPU with 128 SMs, like the RTX 4090; this one has {units}")
PY
echo "installation complete"
[ $# = 0 ] || printf 'start the service with INDEXTTS_MODEL_DIR=%q\n' "$model"
