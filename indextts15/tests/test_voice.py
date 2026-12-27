"""Voices: what the networks make of a recording, against upstream's own results, plain PyTorch and torchaudio"""

import collections
import math

import numpy as np
import pytest
import torch
import torchaudio

from . import reference
from .conftest import level, recording


@pytest.fixture(scope="module")
def encoder(checkpoint):
    from itts.voice import VoiceEncoder

    with torch.inference_mode():
        return VoiceEncoder(*checkpoint)


@torch.inference_mode()
def test_against_upstream(encoder, golden):
    done = {}
    for job in golden:
        for path, cond, speaker in zip(job["refs"], job["cond"], job["speaker"]):
            if path not in done:
                samples, rate = recording(path)[1]()
                a, b = encoder(torch.from_numpy(samples), rate)
                done[path] = level(a, cond.reshape(32, 1280).cuda()), level(b, speaker.reshape(512).cuda())
    latents, speaker = (max(e) for e in zip(*done.values()))
    print(f"{len(done)} recordings: conditioning latents {latents:.1f} dB, speaker embedding {speaker:.1f} dB")
    assert len(done) >= 3 and max(latents, speaker) < -60  # upstream's convolutions use TF32


@pytest.fixture(scope="module")
def exact(checkpoint):
    return reference.Voice(*checkpoint, torch.float64)


def like_speech(frames: int) -> torch.Tensor:
    """Logarithms of a mel spectrum [frames, 100]: smooth spectra that change slowly, and noise"""
    g = torch.Generator("cuda").manual_seed(frames)
    waves = torch.cos(torch.arange(8.0)[:, None] * torch.arange(100.0) * torch.pi / 100).cuda()
    slow = torch.randn(frames, 8, device="cuda", generator=g).cumsum(0) * 0.2
    return (slow @ waves + torch.randn(frames, 100, device="cuda", generator=g) * 0.7 - 5).clip(-11.5, 3)


@torch.inference_mode()
@pytest.mark.parametrize("frames", [5, 6, 7, 33, 64, 65, 66, 128, 129, 130, 131, 257, 1000, 1025, 4000, 10_002])
def test_the_networks_against_plain_pytorch(encoder, exact, frames):
    """In double precision.  With the length changes how the kernels divide their work"""
    mel = like_speech(frames)
    latents = level(encoder.conditioning(mel), exact.conditioning(mel))
    speaker = level(encoder.speaker(mel), exact.speaker(mel))
    print(f"{frames} frames: conditioning latents {latents:.1f} dB, speaker embedding {speaker:.1f} dB")
    assert max(latents, speaker) < -100


@torch.inference_mode()
@pytest.mark.parametrize("frames", [5, 70, 1000])
def test_only_the_frames_count(encoder, frames):
    """Not what is behind them in memory, not what was in the buffers before, and not which block of a kernel is done
    first"""
    mel = like_speech(frames)
    first = encoder.conditioning(mel), encoder.speaker(mel)
    behind = torch.full((frames + 200, 100), torch.nan, device="cuda")
    behind[:frames] = mel
    for _ in range(20):
        torch.cuda.empty_cache()
        blocks = [torch.full((n,), torch.nan, device="cuda") for n in (1 << 17, 1 << 18, 1 << 20, 1 << 24, 1 << 26)]
        del blocks
        again = encoder.conditioning(behind[:frames]), encoder.speaker(behind[:frames])
        assert all(torch.equal(a, b) for a, b in zip(first, again)) and first[0].isfinite().all()


@torch.inference_mode()
@pytest.mark.parametrize("rate", [8000, 11025, 16000, 22050, 24000, 32000, 44100, 48000, 96000])
def test_resampling_is_that_of_torchaudio(encoder, rate):
    # The second length is one at which the rounding of what is left over decides about the last sample
    fits = next(n for n in range(20 * rate, 21 * rate) if n * 24000 % rate == math.gcd(rate, 24000) % rate)
    for samples in (2 * rate + 7, fits):
        x = torch.from_numpy(np.random.default_rng(rate).normal(0, 0.1, samples).astype(np.float32))
        ours, theirs = encoder.resample(x.cuda(), rate), torchaudio.transforms.Resample(rate, 24000)(x[None])[0].cuda()
        assert len(ours) == len(theirs) and level(ours, theirs) < -100


@torch.inference_mode()
@pytest.mark.parametrize("samples", [1024, 1025, 5000, 200_123])
def test_the_spectrum_is_that_of_torch(encoder, samples):
    """Also where it is very small: half of the band is silent, like in a recording with a lower rate"""
    g = torch.Generator("cuda").manual_seed(samples)
    f = torch.fft.rfft(torch.randn(samples, device="cuda", generator=g, dtype=torch.float64))
    f[len(f) // 2 :] *= 1e-5
    x = torch.fft.irfft(f, samples).float()
    bank = torchaudio.functional.melscale_fbanks(513, 0.0, 12000.0, 100, 24000).cuda()

    def mel(x):
        window = torch.hann_window(1024, device="cuda", dtype=x.dtype)
        y = torch.stft(x, 1024, 256, 1024, window, center=True, pad_mode="reflect", return_complex=True)
        return (y.abs().T @ bank.to(x.dtype)).clip(min=1e-7).log()

    ours, exact, theirs = encoder.mel(x[None], 24000), mel(x.double()), mel(x)
    assert ours.shape == exact.shape
    (loud, silent), (_, cufft) = (
        ((y - exact)[:, part].abs().mean().item() for part in (slice(0, 75), slice(82, 100))) for y in (ours, theirs)
    )
    print(f"relative error {loud:.1e}; in the silent half {silent:.1e}, with cuFFT {cufft:.1e}")
    assert loud < 1e-6 and silent < 4 * cufft


@torch.inference_mode()
def test_everything_runs_on_one_stream(encoder):
    """For recordings of any length: see cuda.Graph"""
    stream = torch.cuda.Stream()
    encoder(torch.randn(1, 30000) * 0.1, 24000)
    torch.cuda.synchronize()
    with (
        torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as profile,
        torch.cuda.stream(stream),
    ):
        for samples in [1024, 1500, 2048, 3000, 5000, *range(9000, 400_000, 7919), 700_000, 1_500_000]:
            encoder(torch.randn(1, samples) * 0.1, 24000)
        stream.synchronize()
    events = [
        e
        for e in profile.profiler.kineto_results.events()
        if e.device_type() == torch.profiler.DeviceType.CUDA and e.duration_ns() and "wait" not in e.name().lower()
    ]
    streams = collections.Counter(e.device_resource_id() for e in events)
    print(
        streams,
        collections.Counter(e.name()[:60] for e in events if e.device_resource_id() != streams.most_common(1)[0][0]),
    )
    assert len(streams) == 1 and len(events) > 5000


@torch.inference_mode()
def test_odd_rates_do_not_need_much_memory(encoder):
    torch.cuda.empty_cache()
    before = torch.cuda.memory_reserved()
    for rate in (4001, 12347, 44099, 191999, 767999):
        y = encoder.resample(torch.randn(2 * rate, device="cuda"), rate)
        assert abs(len(y) - 48000) < 100
    assert torch.cuda.memory_reserved() - before < 1 << 30 and len(encoder.resamplers) <= 16


@torch.inference_mode()
@pytest.mark.parametrize("rate", [4001, 16001, 47999, 48001])
def test_limits_at_odd_rates(encoder, rate):
    """What audio.decode lets through can be analysed, whatever ratio stands for the rate"""
    from itts.audio import LONGEST, SHORTEST

    for samples in (-(-SHORTEST * rate // 24000), LONGEST * rate // 24000):
        assert abs(len(encoder.mel(torch.zeros(1, samples), rate)) - (samples * 24000 / rate / 256 + 1)) <= 1


@torch.inference_mode()
@pytest.mark.parametrize("samples", [1024, 5000, 2_560_511])
def test_the_shortest_and_the_longest_recording(encoder, samples):
    a, b = encoder(torch.randn(1, samples) * 0.1, 24000)
    assert a.shape == (32, 1280) and b.shape == (512,) and a.isfinite().all() and b.isfinite().all()


@torch.inference_mode()
@pytest.mark.parametrize("samples", [0, 1023, 2_560_512])
def test_other_lengths_are_refused(encoder, samples):
    """The engine does not ask for them, see audio.SHORTEST, but a kernel that reads somewhere else would be its end"""
    with pytest.raises(ValueError, match="cannot analyse"):
        encoder.mel(torch.zeros(1, samples), 24000)


def test_a_fusion_is_the_mean():
    from itts.voice import fuse

    voices = [torch.randn(32, 1280) for _ in range(5)]
    assert torch.allclose(fuse(voices), sum(voices) / 5, atol=1e-6)
    twice = fuse([voices[0], voices[0], voices[1]])  # as in upstream: who is named twice counts twice
    assert torch.allclose(twice, (2 * voices[0] + voices[1]) / 3, atol=1e-6)
