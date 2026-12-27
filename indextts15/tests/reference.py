"""The networks of IndexTTS 1.5 and the sampler of vLLM in plain PyTorch: what the kernels are compared with."""

import math

import torch
import torch.nn.functional as F

D, LAYERS, HEADS = 1280, 24, 20
START_TEXT, STOP_TEXT, START, STOP, V = 0, 1, 8192, 8193, 8194


def noise(seed: int, step: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
    """The elements `ids` of what torch.empty(V).exponential_(generator) yields on the GPU in its `step`-th call:
    Philox4x32-10"""
    low = 0xFFFFFFFF
    zero = torch.zeros_like(ids)
    x = [zero + step, zero, ids, zero]
    k0, k1 = seed & low, seed >> 32 & low

    def product(a, c):  # 32 x 32 bits -> (high, low) without overflow of int64
        lo, hi = a * (c & 0xFFFF), a * (c >> 16)
        s = lo + ((hi & 0xFFFF) << 16)
        return (hi >> 16) + (s >> 32), s & low

    for _ in range(10):
        (h0, l0), (h1, l1) = product(x[0], 0xD2511F53), product(x[2], 0xCD9E8D57)
        x = [h1 ^ x[1] ^ k0, l1, h0 ^ x[3] ^ k1, l0]
        k0, k1 = (k0 + 0x9E3779B9) & low, (k1 + 0xBB67AE85) & low
    c = torch.tensor(2.3283064e-10, dtype=torch.float32, device=ids.device).double()
    u = (x[0].float().double() * c + c / 2).float()  # a fused multiply-add
    eps = torch.finfo(torch.float32).eps
    return torch.where(u >= 1 - eps / 2, torch.full_like(u, eps / 2), -torch.log(u))


def eight_bits(x: torch.Tensor) -> torch.Tensor:
    """Keys or values [..., 64] as the decoder keeps them: 16 channels share a scale with 2 bits of mantissa"""
    y = x.float().unflatten(-1, (4, 16))
    b = ((y.abs().amax(-1, keepdim=True) * 1.007875).view(torch.int32) + 0x1FFFFF) >> 21
    s = (b.clamp_min(113 << 2) << 21).view(torch.float32)
    return ((y * (128 / s)).round() * s / 128).flatten(-2)


class GPT:
    def __init__(
        self,
        weights: dict[str, torch.Tensor],
        changed: dict[str, torch.Tensor] | None = None,
        rounded_cache: bool = False,
    ):
        """changed: matrices that replace those of the checkpoint"""
        parts = ("gpt.h.", "gpt.ln_f.", "final_norm.", "mel_", "text_embedding.", "text_pos_embedding.")
        self.w = {k: v.to("cuda", torch.float32) for k, v in weights.items() if k.startswith(parts)}
        self.w |= {k: v.to("cuda", torch.float32) for k, v in (changed or {}).items()}
        self.rounded_cache = rounded_cache

    def text(self, ids: list[int]) -> torch.Tensor:
        t = torch.tensor([START_TEXT, *ids, STOP_TEXT], device="cuda")
        return self.w["text_embedding.weight"][t] + self.w["text_pos_embedding.emb.weight"][: len(t)]

    def speech(self, tokens: list[int], places: list[int]) -> torch.Tensor:
        t, p = (torch.tensor(x, device="cuda", dtype=torch.long) for x in (tokens, places))
        return self.w["mel_embedding.weight"][t] + self.w["mel_pos_embedding.emb.weight"][p]

    def prompt(self, conditions: torch.Tensor, ids: list[int], stop_text: bool = True) -> torch.Tensor:
        text = self.text(ids)
        return torch.cat(
            [conditions.to("cuda", torch.float32), text if stop_text else text[:-1], self.speech([START], [0])]
        )

    def run(self, x: torch.Tensor, cache: list | None = None) -> torch.Tensor:
        """x [T, D] -> residual behind the last layer.  cache: [(keys, values)] of the layers, gets longer"""
        w, T = self.w, len(x)
        for i in range(LAYERS):
            p = f"gpt.h.{i}."
            y = F.layer_norm(x, (D,), w[p + "ln_1.weight"], w[p + "ln_1.bias"], 1e-5)
            q, k, v = (
                z.view(T, HEADS, 64).transpose(0, 1)
                for z in (y @ w[p + "attn.c_attn.weight"] + w[p + "attn.c_attn.bias"]).split(D, -1)
            )
            if self.rounded_cache:
                k, v = eight_bits(k), eight_bits(v)
            if cache is not None:
                if len(cache) > i:
                    k, v = torch.cat([cache[i][0], k], 1), torch.cat([cache[i][1], v], 1)
                    cache[i] = k, v
                else:
                    cache.append((k, v))
            seen = torch.ones(T, k.shape[1], dtype=torch.bool, device="cuda").tril(k.shape[1] - T)
            y = (
                F.scaled_dot_product_attention(q[None], k[None], v[None], attn_mask=seen)[0]
                .transpose(0, 1)
                .reshape(T, D)
            )
            x = x + y @ w[p + "attn.c_proj.weight"] + w[p + "attn.c_proj.bias"]
            y = F.layer_norm(x, (D,), w[p + "ln_2.weight"], w[p + "ln_2.bias"], 1e-5)
            y = F.gelu(y @ w[p + "mlp.c_fc.weight"] + w[p + "mlp.c_fc.bias"], approximate="tanh")
            x = x + y @ w[p + "mlp.c_proj.weight"] + w[p + "mlp.c_proj.bias"]
        return x

    def norms(self, x: torch.Tensor) -> torch.Tensor:
        w = self.w
        x = F.layer_norm(x, (D,), w["gpt.ln_f.weight"], w["gpt.ln_f.bias"], 1e-5)
        return F.layer_norm(x, (D,), w["final_norm.weight"], w["final_norm.bias"], 1e-5)

    def logits(self, residual: torch.Tensor) -> torch.Tensor:
        """Without the bias of the head: upstream's model does not hand it over to vLLM"""
        return self.norms(residual) @ self.w["mel_head.weight"].T

    def latents(self, conditions: torch.Tensor, ids: list[int], codes: list[int]) -> torch.Tensor:
        """Upstream's second pass: the input of the vocoder [len(codes), D]"""
        c = [START, *codes, STOP]
        x = torch.cat([conditions.to("cuda", torch.float32), self.text(ids), self.speech(c, list(range(len(c))))])
        return self.norms(self.run(x))[-len(c) :][:-2]


def seen(tokens: list[int], start: list[int]) -> torch.Tensor:
    """[n, V]: which tokens the repetition penalty hits when the i-th one is drawn; start: those from the beginning"""
    m = torch.zeros(len(tokens), V, dtype=torch.bool, device="cuda")
    m[:, start] = True
    for i, t in enumerate(tokens[:-1]):
        m[i + 1 :, t] = True
    return m


def draw(
    logits: torch.Tensor, seen: torch.Tensor, seed: int, first: int = 0, dtype: torch.dtype = torch.half
) -> tuple[torch.Tensor, torch.Tensor]:
    """What the V0 engine of vLLM draws in the steps first, first + 1, ... from logits [n, V] in fp16: tokens, and the
    law"""
    x = logits.to(dtype)
    penalty = torch.where(seen, 10.0, 1.0).to(dtype)
    x = (x * torch.where(x > 0, 1.0 / penalty, penalty)).float()
    s, order = x.sort(-1)
    s = s.masked_fill(s < s[:, -30, None], -torch.inf)
    out = s.softmax(-1).cumsum(-1) <= 1 - torch.tensor(0.7998046875, device="cuda")  # 0.8 in fp16
    out[:, -1] = False
    law = torch.empty_like(s).scatter_(-1, order, s.masked_fill(out, -torch.inf)).softmax(-1)
    n = len(x)
    ids, steps = torch.arange(V, device="cuda").expand(n, V), torch.arange(first, first + n, device="cuda")[:, None]
    return (law / noise(seed, steps, ids)).argmax(-1), law


# ---- voice ---------------------------------------------------------------------------------------
class Voice:
    """The conformer with the perceiver on top, and the ECAPA-TDNN"""

    def __init__(self, gpt: dict[str, torch.Tensor], vocoder: dict[str, torch.Tensor], dtype=torch.float32):
        def part(weights, name):
            return {k.removeprefix(name): v.to("cuda", dtype) for k, v in weights.items() if k.startswith(name)}

        self.c, self.p = part(gpt, "conditioning_encoder."), part(gpt, "perceiver_encoder.")
        self.s, self.dtype = part(vocoder, "speaker_encoder."), dtype

    def conditioning(self, mel: torch.Tensor) -> torch.Tensor:
        """mel [frames, 100] -> [32, 1280]"""
        c, p = self.c, self.p

        def norm(x, n):
            return F.layer_norm(x, x.shape[-1:], c[n + ".weight"], c[n + ".bias"], 1e-5)

        def linear(x, n, w=c):
            return F.linear(x, w[n + ".weight"], w.get(n + ".bias"))

        def conv(x, n, **settings):
            return F.conv1d(x.T[None], c[n + ".weight"], c[n + ".bias"], **settings)[0].T

        def heads(x):  # -> [8, T, 64]
            return x.unflatten(-1, (8, 64)).transpose(0, 1)

        def attend(score, v):
            return ((score / 8).softmax(-1) @ v).transpose(0, 1).flatten(1)

        x = F.conv2d(mel[None, None].to(self.dtype), c["embed.conv.0.weight"], c["embed.conv.0.bias"], stride=2)
        x = linear(x[0].relu().transpose(0, 1).flatten(1), "embed.out.0") * math.sqrt(512)
        places = c["embed.pos_enc.pe"][0, : len(x)]
        for i in range(6):
            n = f"encoders.{i}."
            a, m, f = n + "self_attn.", n + "conv_module.", n + "feed_forward."
            y = norm(x, n + "norm_mha")
            q, k, v = (heads(linear(y, a + "linear_" + j)) for j in "qkv")
            r = heads(linear(places, a + "linear_pos"))
            u, w = (c[a + "pos_bias_" + j][:, None] for j in "uv")
            x = x + linear(attend((q + u) @ k.mT + (q + w) @ r.mT, v), a + "linear_out")
            y = F.glu(conv(norm(x, n + "norm_conv"), m + "pointwise_conv1"))
            y = F.silu(norm(conv(y, m + "depthwise_conv", padding=7, groups=512), m + "norm"))
            x = x + conv(y, m + "pointwise_conv2")
            x = x + linear(F.silu(linear(norm(x, n + "norm_ff"), f + "w_1")), f + "w_2")
            x = norm(x, n + "norm_final")
        x, z = linear(norm(x, "after_norm"), "proj_context", p), p["latents"]
        for n in ("layers.0.", "layers.1."):
            k, v = map(heads, linear(torch.cat([z, x]), n + "0.to_kv", p).chunk(2, -1))
            z = z + linear(attend(heads(linear(z, n + "0.to_q", p)) @ k.mT, v), n + "0.to_out", p)
            y, gate = linear(z, n + "1.0", p).chunk(2, -1)
            z = z + linear(y * F.gelu(gate), n + "1.2", p)
        return F.normalize(z, dim=-1) * math.sqrt(1280) * p["norm.gamma"]

    def speaker(self, mel: torch.Tensor) -> torch.Tensor:
        """mel [frames, 100] -> [512]"""
        s = self.s

        def conv(x, n, dilation=1):
            w = s[n + ".conv.weight"]
            if (pad := w.shape[-1] // 2 * dilation) > 0:
                x = F.pad(x, (pad, pad), mode="reflect")
            return F.conv1d(x, w, s[n + ".conv.bias"], dilation=dilation)

        def norm(x, n):
            of = (s[f"{n}.norm.{j}"] for j in ("running_mean", "running_var", "weight", "bias"))
            return F.batch_norm(x, *of)

        def tdnn(x, n, dilation=1):
            return norm(conv(x, n + ".conv", dilation).relu(), n + ".norm")

        def statistics(x, weights):
            mean = (weights * x).sum(-1, keepdim=True)
            return mean, (weights * (x - mean).square()).sum(-1, keepdim=True).clamp(1e-12).sqrt()

        x, made = tdnn(mel.T[None].to(self.dtype), "blocks.0"), []
        for i in (1, 2, 3):
            n = f"blocks.{i}."
            y = list(tdnn(x, n + "tdnn1").chunk(8, 1))
            for k in range(1, 8):
                y[k] = tdnn(y[k] + y[k - 1] if k > 1 else y[k], f"{n}res2net_block.blocks.{k - 1}", i + 1)
            y = tdnn(torch.cat(y, 1), n + "tdnn2")
            gate = conv(y.mean(-1, keepdim=True), n + "se_block.conv1").relu()
            x = x + y * conv(gate, n + "se_block.conv2").sigmoid()
            made.append(x)
        x = tdnn(torch.cat(made, 1), "mfa")
        whole = torch.cat([x, *(v.expand_as(x) for v in statistics(x, 1 / x.shape[-1]))], 1)
        weights = conv(tdnn(whole, "asp.tdnn").tanh(), "asp.conv").softmax(-1)
        return conv(norm(torch.cat(statistics(x, weights), 1), "asp_bn"), "fc")[0, :, 0]


# ---- vocoder -------------------------------------------------------------------------------------
def vocoder_weights(checkpoint: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    out = {}
    for k, v in checkpoint.items():
        if k.endswith("weight_g"):
            out[k[: -len(".conv.weight_g")] if ".conv.weight_g" in k else k[: -len("_g")]] = torch._weight_norm(
                checkpoint[k[:-1] + "v"], v, 0
            ).cuda()
        elif not k.endswith("weight_v"):
            out[k] = v.cuda()
    return out


def activation(x: torch.Tensor, w: dict, p: str) -> torch.Tensor:
    """Snake with twice the sampling rate, with the borders of upstream's CUDA kernel: the input is continued by 5 equal
    samples"""
    a, b = (torch.exp(w[f"{p}.act.{n}"])[None, :, None] for n in ("alpha", "beta"))
    up, down, channels = w[p + ".upsample.filter"], w[p + ".downsample.lowpass.filter"], x.shape[1]
    y = F.pad(F.pad(x, (5, 5), mode="replicate"), (6, 6))
    # sample j of the doubled signal is at j + 27
    y = 2 * F.conv_transpose1d(y, up.expand(channels, -1, -1), stride=2, groups=channels)
    y = y + torch.sin(y * a) ** 2 / (b + 1e-9)
    return F.conv1d(y[..., 27 - 5 : 27 + 2 * x.shape[-1] + 6], down.expand(channels, -1, -1), stride=2, groups=channels)


def vocode(latents: torch.Tensor, speaker: torch.Tensor, w: dict[str, torch.Tensor]) -> torch.Tensor:
    """latents [n, 1280], speaker [512] -> samples [1024 n]"""
    x = F.conv1d(latents.T[None], w["conv_pre.weight"], w["conv_pre.bias"], padding=3)
    x = x + (w["cond_layer.weight"][..., 0] @ speaker + w["cond_layer.bias"])[None, :, None]
    for i, (stride, size) in enumerate(((4, 8), (4, 8), (4, 4), (4, 4), (2, 4), (2, 4))):
        x = F.conv_transpose1d(
            x, w[f"ups.{i}.0.weight"], w[f"ups.{i}.0.bias"], stride=stride, padding=(size - stride) // 2
        )
        x = x + (w[f"conds.{i}.weight"][..., 0] @ speaker + w[f"conds.{i}.bias"])[None, :, None]
        total = 0
        for j, kernel in enumerate((3, 7, 11)):
            p, h = f"resblocks.{i * 3 + j}.", x
            for m, dilation in enumerate((1, 3, 5)):
                y = activation(h, w, f"{p}activations.{2 * m}")
                y = F.conv1d(
                    y,
                    w[f"{p}convs1.{m}.weight"],
                    w[f"{p}convs1.{m}.bias"],
                    dilation=dilation,
                    padding=(kernel - 1) * dilation // 2,
                )
                y = activation(y, w, f"{p}activations.{2 * m + 1}")
                h = h + F.conv1d(y, w[f"{p}convs2.{m}.weight"], w[f"{p}convs2.{m}.bias"], padding=(kernel - 1) // 2)
            total = total + h
        x = total / 3
    return torch.tanh(
        F.conv1d(activation(x, w, "activation_post"), w["conv_post.weight"], w["conv_post.bias"], padding=3)
    )[0, 0]


def mel_distance(a: torch.Tensor, b: torch.Tensor) -> float:
    """Mean difference of the log-mel spectra of two clips with the same timing, in dB; what is 60 dB below the loudest
    place does not count"""
    import torchaudio

    mel = torchaudio.transforms.MelSpectrogram(24000, n_fft=1024, hop_length=256, n_mels=80)
    x, y = (mel(z.float().flatten().cpu()).clamp_min(1e-10).log10() * 10 for z in (a, b))
    floor = torch.maximum(x.max(), y.max()) - 60
    return (x.clamp_min(floor) - y.clamp_min(floor)).abs().mean().item()
