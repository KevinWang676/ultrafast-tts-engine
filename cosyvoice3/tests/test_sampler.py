"""Goodness of fit of tokens drawn by the GPU sampling kernel against the exact upstream law."""

import numpy as np
import torch
from scipy.stats import chi2

from cv3.lm import CODES, ROW, SPEECH_VOCAB, SpeechLM
from tests.reference import ras_law

ROWS, DRAWS = 64, 3000


def cases_from(golden, rng):
    """(logits, history, stop allowed): real decoding states, preferring those where the repetition rule can fire, plus
    synthetic extremes."""
    real = []
    for c in golden["cases"].values():
        toks = c["llm"][0][1]
        for n in range(11, len(toks)):
            real.append((c["tf_logits"][n].double().numpy(), toks[:n]))
    fires = [r for r in real if (torch.from_numpy(r[0]).softmax(0).numpy()[np.unique(r[1][-10:])] > 0.05).any()]

    def pick(xs, k):
        return [xs[i] for i in rng.choice(len(xs), k, replace=False)]

    out = [(logits, h, True) for logits, h in pick(fires, 10) + pick(real, 10)]
    out += [(logits, h, False) for logits, h in pick(real, 2)]
    out += [
        (c["tf_logits"][len(c["llm"][0][1])].double().numpy(), c["llm"][0][1], stop)
        for c in list(golden["cases"].values())[:2]
        for stop in (True, False)
    ]
    for temp in (0.3, 1.0, 3.0):  # flat to peaked, with and without a short history
        for h in (0, 1, 3, 25):
            logits = rng.normal(0, 1, SPEECH_VOCAB) * temp
            logits[rng.choice(SPEECH_VOCAB, 30, replace=False)] += rng.uniform(5, 9, 30)
            out.append((logits, rng.choice(np.argsort(-logits)[:12], h).tolist(), True))
    return out


def test_sampler_follows_the_upstream_law(golden, weights):
    rng = np.random.default_rng(5)
    lm = SpeechLM(weights("llm"), slots=ROWS, bits=10, max_tokens=64)
    cases = cases_from(golden, rng)
    n_cases = len(cases)
    row_case = np.arange(ROWS) % n_cases
    laws = []
    logits = torch.zeros(ROWS, lm.logits.shape[1])
    for row, h, stop in cases:
        p = row.astype(np.float32).astype(np.float64)
        if not stop:
            p[CODES:] = -np.inf
        p = np.exp(p - p.max())
        laws.append(ras_law(p / p.sum(), h))
    recs = np.zeros(ROWS, ROW)
    for r, k in enumerate(row_case):
        row, h, stop = cases[k]
        logits[r, :SPEECH_VOCAB] = torch.from_numpy(row.astype(np.float32))
        recs[r]["slot"], recs[r]["n"], recs[r]["min_len"], recs[r]["max_len"] = r, len(h), 0 if stop else 10**6, 10**6
        for j in range(max(0, len(h) - 10), len(h)):
            recs[r]["recent"][j % 10] = h[j]
    logits, counts = logits.cuda(), torch.zeros(ROWS, SPEECH_VOCAB, dtype=torch.int64).cuda()
    one = torch.ones(ROWS, dtype=torch.int64).cuda()
    idx = torch.arange(ROWS).cuda()
    with torch.cuda.stream(lm.stream):
        lm.logits[:ROWS].copy_(logits)
        for _ in range(DRAWS):
            recs["seed"] = rng.integers(0, 2**62, ROWS)
            lm.set_rows(dict(enumerate(recs)))
            lm.mod["lm_sample"](lm.stream, ROWS, 512, lm.logits, lm.row, lm.picks)
            counts.index_put_((idx, lm.picks.long()), one, accumulate=True)
    lm.stream.synchronize()
    counts = counts.cpu().numpy()
    stat = dof = 0
    worst = 1.0
    for k in range(n_cases):
        obs = counts[row_case == k].sum(0)
        exp = laws[k] * obs.sum()
        assert obs[laws[k] == 0].sum() == 0  # nothing outside the support
        big = exp >= 8
        o, e = np.append(obs[big], obs[~big].sum()), np.append(exp[big], exp[~big].sum())
        if e[-1] < 8:  # fold a too small remainder into the smallest bin
            j = np.argmin(e[:-1])
            o[j] += o[-1]
            e[j] += e[-1]
            o, e = o[:-1], e[:-1]
        if len(o) < 2:
            continue
        s = ((o - e) ** 2 / e).sum()
        p = chi2.sf(s, len(o) - 1)
        worst = min(worst, p)
        stat, dof = stat + s, dof + len(o) - 1
    total = chi2.sf(stat, dof)
    print(f"{n_cases} cases, {counts.sum()} draws: chi2 {stat:.1f} on {dof} dof, p={total:.3f}, smallest {worst:.4f}")
    assert total > 1e-3 and worst > 1e-3 / n_cases
