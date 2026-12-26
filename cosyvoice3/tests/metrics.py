"""Distances between two renderings of the same speech that ignore phase."""

import torch
import torchaudio


def spectral_error(a: torch.Tensor, b: torch.Tensor) -> float:
    """Relative error of the STFT magnitudes."""
    x, y = (
        torch.stft(v, 1024, 256, window=torch.hann_window(1024, device=v.device), return_complex=True).abs()
        for v in (a, b)
    )
    return ((x - y).norm() / x.norm()).item()


def mel_distance(a: torch.Tensor, b: torch.Tensor) -> float:
    """Mean absolute difference of log-mel levels in dB over the 60 dB below the peak."""
    to_mel = torchaudio.transforms.MelSpectrogram(24000, 1024, hop_length=256, n_mels=80, power=2.0).to(a.device)
    x, y = (10 * torch.log10(to_mel(v) + 1e-12) for v in (a, b))
    floor = x.max() - 60
    return (x.clamp(min=floor) - y.clamp(min=floor)).abs().mean().item()
