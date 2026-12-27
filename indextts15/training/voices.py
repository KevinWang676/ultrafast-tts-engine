"""Voices for the training: voices.py MODEL_DIR RECORDINGS OUT.pt [--altered 0.6] [--held-out 0.04]

RECORDINGS has a directory for every speaker with recordings of 2 to 14 seconds in it (anything that libsndfile reads).
One to three recordings of a speaker, one after the other, are a voice.  Six out of ten are altered, so that the draft
network hears more voices than there are speakers: faster and higher or slower and lower, another tone, a narrower band,
a room, noise.  Speakers are held out as a whole for checking.  OUT.pt is {"train": latents [n, 32, 1280] in fp16,
"dev": ...}.
"""

from __future__ import annotations

import argparse
import math
import multiprocessing
import random
import sys
from pathlib import Path

import numpy as np

RATE, SUFFIXES = 24000, {".wav", ".flac", ".ogg", ".mp3", ".opus"}


def alter(x, rate: int, rng: random.Random) -> tuple:
    """x [samples] -> (a changed version of it, what has been done)"""
    import torch
    import torchaudio.functional as A

    notes, noise = [], torch.Generator().manual_seed(rng.getrandbits(60))
    if rng.random() < 0.55:  # another speaker: played faster or slower
        f = math.exp(rng.uniform(-0.24, 0.24))
        x = A.resample(x, max(1, round(rate * f / 100)) * 100, rate, lowpass_filter_width=12)
        notes.append(f"x{1 / f:.2f}")
    if rng.random() < 0.35:
        for _ in range(rng.choice((1, 2, 3))):
            centre = math.exp(rng.uniform(math.log(120), math.log(min(9000, rate * 0.45))))
            x = A.equalizer_biquad(x, rate, centre, rng.uniform(-9, 9), rng.uniform(0.4, 2))
        notes.append("tone")
    if rng.random() < 0.22:
        edge = min(rng.uniform(3500, 11000), rate * 0.45)
        x = A.lowpass_biquad(A.lowpass_biquad(x, rate, edge), rate, edge)
        notes.append("band")
    if rng.random() < 0.15:
        n = int(rate * rng.uniform(0.08, 0.5))  # 60 dB of decay
        room = torch.randn(n, generator=noise) * torch.exp(-torch.arange(n) / n * 6.9)
        room[0] = rng.uniform(4, 14)
        x = A.fftconvolve(x, room / room.norm())[: len(x)]
        notes.append("room")
    if rng.random() < 0.2:
        x = x + torch.randn(len(x), generator=noise) * x.square().mean().sqrt() * 10 ** (-rng.uniform(14, 42) / 20)
        notes.append("noise")
    return x, notes


def prepare(job: tuple[list[str], int, float]) -> tuple[np.ndarray, list[str]] | None:
    """The sound of a voice at 24 kHz, and what has been done to it.  None if there is too little of it"""
    import soundfile
    import torch
    import torchaudio.functional as A

    torch.set_num_threads(1)
    paths, seed, altered = job
    rng, parts, rate = random.Random(seed), [], None
    for path in paths:
        try:
            x, r = soundfile.read(path, dtype="float32", always_2d=True)
        except soundfile.LibsndfileError:
            continue
        if r == (rate := rate or r):
            parts.append(torch.from_numpy(x).mean(1)[: 14 * rate])
    x = torch.cat(parts)[: 30 * rate] if parts else torch.zeros(1)
    if rate is None or len(x) < 1.6 * rate or x.abs().max() < 1e-3:
        return None
    x, notes = alter(x, rate, rng) if rng.random() < altered else (x, [])
    x = x / x.abs().max() * 10 ** (-rng.choice((0, 0, rng.uniform(0, 20))) / 20)
    return A.resample(x, rate, RATE).numpy(), notes


def gather(root: Path, most: int, held_out: float, rng: random.Random) -> list[tuple[str, list[str]]]:
    """[(split, recordings of a voice)]"""
    speakers = sorted(p for p in root.iterdir() if p.is_dir())
    rng.shuffle(speakers)
    out = []
    for i, speaker in enumerate(speakers):
        paths = sorted(str(p) for p in speaker.rglob("*") if p.suffix.lower() in SUFFIXES)
        rng.shuffle(paths)
        for _ in range(most):
            if paths:
                n = rng.choice((1, 1, 1, 2, 3))
                out.append(("dev" if i < len(speakers) * held_out else "train", paths[:n]))
                paths = paths[n:]
    rng.shuffle(out)
    return out


def main(args) -> None:
    import torch

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from itts.voice import VoiceEncoder

    torch.set_grad_enabled(False)
    rng = random.Random(args.seed)
    jobs = gather(Path(args.recordings), args.voices_per_speaker, args.held_out, rng)
    files = (f"{args.model_dir}/{name}.pth" for name in ("gpt", "bigvgan_generator"))
    gpt, vocoder = (torch.load(f, map_location="cpu", weights_only=True, mmap=True) for f in files)
    encoder = VoiceEncoder(gpt.get("model", gpt), vocoder.get("generator", vocoder))
    latents, unusable, changed = {"train": [], "dev": []}, 0, 0
    with multiprocessing.get_context("spawn").Pool(args.processes) as pool:
        work = [(paths, rng.getrandbits(60), args.altered) for _, paths in jobs]
        for i, ((split, _), made) in enumerate(zip(jobs, pool.imap(prepare, work, 8)), 1):
            if made is None:
                unusable += 1
                continue
            sound, notes = made
            latents[split].append(encoder.conditioning(encoder.mel(torch.from_numpy(sound)[None], RATE)).half().cpu())
            changed += bool(notes)
            if i % 1000 == 0:
                print(f"{i} of {len(jobs)}", flush=True)
    torch.save({k: torch.stack(v) for k, v in latents.items() if v}, args.out)
    count = {k: len(v) for k, v in latents.items()}
    print(
        f"{count['train']} voices for training, {count['dev']} held out, {changed} of them altered; {unusable} unusable"
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("model_dir", "recordings", "out"):
        ap.add_argument(name)
    ap.add_argument("--altered", type=float, default=0.6, help="share of the voices that are altered")
    ap.add_argument("--held-out", type=float, default=0.04, help="share of the speakers")
    ap.add_argument("--voices-per-speaker", type=int, default=12, help="at most")
    ap.add_argument("--processes", type=int, default=8)
    ap.add_argument("--seed", type=int, default=5)
    main(ap.parse_args())
