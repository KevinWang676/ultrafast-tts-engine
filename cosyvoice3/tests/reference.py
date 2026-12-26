"""Direct, unoptimised fp32 transcription of the upstream DiT step; used to localise numerical differences."""

import torch
import torch.nn.functional as F


def rope_first64(x, freqs):
    a, rest = x[..., :64], x[..., 64:]
    f = freqs.repeat_interleave(2, -1)
    r = torch.stack([-a[..., 1::2], a[..., 0::2]], -1).flatten(-2)
    return torch.cat([a * f.cos() + r * f.sin(), rest], -1)


def dit_step(sd, x, mu, cond, spk, temb, trace=None):
    """x, mu, cond: [T, 80]; spk: [80]; temb: [1024] (time embedding).  Returns the velocity [T, 80]."""
    e = "decoder.estimator."

    def lin(n, v):
        return F.linear(v, sd[n + ".weight"], sd[n + ".bias"])

    note = (lambda k, v: trace.__setitem__(k, v)) if trace is not None else (lambda k, v: None)
    T = len(x)
    h0 = lin(e + "input_embed.proj", torch.cat([x, cond, mu, spk[None].expand(T, -1)], -1))
    note("h0", h0)
    h = h0.T[None]
    for i in (1, 2):
        h = F.mish(
            F.conv1d(
                F.pad(h, (30, 0)),
                sd[e + f"input_embed.conv_pos_embed.conv{i}.0.weight"],
                sd[e + f"input_embed.conv_pos_embed.conv{i}.0.bias"],
                groups=16,
            )
        )
        note(f"conv{i}", h[0].T)
    h = h[0].T + h0
    note("x0", h)
    freqs = torch.arange(T, device=x.device).float()[:, None] * sd[e + "rotary_embed.inv_freq"][None]
    c = F.silu(temb)
    for i in range(22):
        p = f"{e}transformer_blocks.{i}."
        sa, ca, ga, sm, cm, gm = lin(p + "attn_norm.linear", c).chunk(6)
        y = F.layer_norm(h, (1024,), eps=1e-6) * (1 + ca) + sa
        q, k, v = (lin(p + f"attn.to_{n}", y) for n in "qkv")
        q, k = rope_first64(q, freqs), rope_first64(k, freqs)
        q, k, v = (t.view(T, 16, 64).transpose(0, 1)[None] for t in (q, k, v))
        a = lin(p + "attn.to_out.0", F.scaled_dot_product_attention(q, k, v)[0].transpose(0, 1).reshape(T, 1024))
        h = h + ga * a
        y = F.layer_norm(h, (1024,), eps=1e-6) * (1 + cm) + sm
        h = h + gm * lin(p + "ff.ff.2", F.gelu(lin(p + "ff.ff.0.0", y), approximate="tanh"))
        note(f"x{i + 1}", h)
    s, t = lin(e + "norm_out.linear", c).chunk(2)
    return lin(e + "proj_out", F.layer_norm(h, (1024,), eps=1e-6) * (1 + s) + t)


def nucleus(p, top_p=0.8, top_k=25):
    """cosyvoice.utils.common.nucleus_sampling as a distribution."""
    import numpy as np

    keep, cum = [], 0.0
    for i in np.argsort(-p, kind="stable"):
        if not (cum < top_p and len(keep) < top_k):
            break
        cum += p[i]
        keep.append(i)
    q = np.zeros_like(p)
    q[keep] = p[keep]
    return q / q.sum()


def ras_law(p, history, win=10, tau=0.1):
    """Exact distribution of cosyvoice.utils.common.ras_sampling: all first draws, then the conditional redraw."""
    import numpy as np

    q, out, recent = nucleus(p), np.zeros_like(p), list(history)[-win:]
    for t in np.nonzero(q)[0]:
        if sum(int(x) == t for x in recent) >= win * tau:
            r = p.copy()
            r[t] = 0.0
            out += q[t] * r / r.sum()
        else:
            out[t] += q[t]
    return out
