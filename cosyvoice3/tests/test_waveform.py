"""Speech tokens -> waveform, both stages together, against upstream (fp32).

Two correct implementations do not give the same samples here: the vocoder integrates its f0 estimate to a phase, so the
last bits of the mel move the phase of long voiced stretches.  The yardstick is therefore upstream itself: its fp16
mode, and its fp32 mode with the mel disturbed by white noise of the size of the engine's deviation.  How far these bits
move the phase is a matter of chance, so the result is a mean over several runs, whose inputs differ by 1e-6."""

import numpy as np
import torch

from cv3.flow import FlowDecoder
from cv3.vocoder import Vocoder

from . import upstream
from .metrics import mel_distance, spectral_error

RUNS = 5


def test_waveform_is_as_close_as_upstream_to_itself(weights, noise, golden, reference):
    flow, voc = FlowDecoder(weights("flow"), noise[0]), Vocoder(weights("hift"), noise[1])
    rows, gen = [], torch.Generator("cuda").manual_seed(0)

    def disturbed(x, size):
        return x + size * torch.randn(x.shape, device="cuda", generator=gen)

    for name, c in golden["cases"].items():
        for k, _ in c["flow"]:
            tokens = torch.cat([k["prompt_token"], k["token"]], 1)[0].long().cuda()
            prompt, speaker = k["prompt_feat"][0].cuda(), k["embedding"][0].cuda()
            mel = upstream.mel(reference["flow"], tokens, prompt, speaker)
            ref, runs = upstream.wave(reference["hift"], mel), []
            for _ in range(RUNS):
                it = tokens, disturbed(prompt, 1e-6), speaker
                ours = flow.solve([it])[0]
                shaken = disturbed(mel, (ours - mel).square().mean().sqrt())
                half = upstream.mel(reference["flow"], *it, autocast=True)
                waves = [voc([ours])[0][0, : len(ref)], *(upstream.wave(reference["hift"], m) for m in (shaken, half))]
                runs.append([f(ref, w) for f in (spectral_error, mel_distance) for w in waves])
            row = np.mean(runs, 0)
            rows.append(row)
            print(
                f"{name:9s} {len(ref) / 24000:5.1f} s  STFT error: engine {row[0]:.3f}, "
                f"upstream disturbed {row[1]:.3f}, upstream fp16 {row[2]:.3f};  "
                f"log-mel distance: {row[3]:.3f} / {row[4]:.3f} / {row[5]:.3f} dB"
            )
    mean = np.mean(rows, 0)
    print("mean:", " ".join(f"{v:.3f}" for v in mean))
    assert mean[0] <= mean[2] and mean[3] <= mean[5]
