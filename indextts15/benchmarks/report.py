"""Paired comparison of two systems: report.py JOBS.jsonl UPSTREAM_DIR ENGINE_DIR SCORES.json...

Rounds of the same job are averaged first; intervals are 95 % bootstrap intervals over jobs (10,000 resamples).  Limits:
docs/ACCEPTANCE.md, section 3.
"""

import json
import sys
from pathlib import Path

import numpy as np

LIMITS = {
    "error rate": (-np.inf, 0.005),
    "speaker similarity": (-0.01, np.inf),
    "DNSMOS": (-0.05, np.inf),
    "DNSMOS P.808": (-0.05, np.inf),
    "UTMOS": (-0.05, np.inf),
    "duration ratio": (0.97, 1.03),
}


def main(jobs_path: str, upstream: str, engine: str, *scores: str) -> None:
    with open(jobs_path, encoding="utf-8") as f:
        jobs = {j["id"]: j for j in map(json.loads, f)}
    table: dict[str, dict[str, dict[str, list[float]]]] = {}
    mute: dict[str, int] = {}
    for path in scores:
        for system, files in json.loads(Path(path).read_text("utf-8")).items():
            for name, values in files.items():
                row = table.setdefault(system.rstrip("/"), {}).setdefault(name.rsplit(".", 2)[0], {})
                for k, v in values.items():
                    if k == "heard":
                        mute[system.rstrip("/")] = mute.get(system.rstrip("/"), 0) + (not v.strip(" ,.!?，。！？"))
                    else:
                        row.setdefault(k, []).append(v)
    a, b = (table[d.rstrip("/")] for d in (upstream, engine))
    both, rng = [j for j in jobs if j in a and j in b], np.random.default_rng(0)
    groups = {"all": both} | {lang: [j for j in both if jobs[j]["lang"] == lang] for lang in ("zh", "en")}
    groups |= {"voice fusion": [j for j in both if jobs[j]["mode"] == "fusion"]}
    groups |= {
        f"{m}, {lang}, {k}": g
        for m in ("single", "fusion", "other")
        for lang in ("zh", "en")
        for k in ("short", "sentence", "long")
        if (g := [j for j in both if (jobs[j]["mode"], jobs[j]["lang"], jobs[j]["kind"]) == (m, lang, k)])
    }
    for system in (upstream, engine):
        rows = table[system.rstrip("/")]
        clips = sum(len(r["errors"]) for r in rows.values() if "errors" in r)
        wrong = sum(e > 0.5 * n for r in rows.values() if "errors" in r for e, n in zip(r["errors"], r["length"]))
        longest = max((x for r in rows.values() for x in r.get("seconds", [])), default=0)
        if clips:
            print(
                f"{system}: {clips} clips; nothing recognised in {mute.get(system.rstrip('/'), 0)}, more than half of "
                f"the text wrong in {wrong}; the longest one has {longest:.0f} s"
            )
    for title, ids in groups.items():
        if not ids:
            continue
        print(f"\n{title}: {len(ids)} jobs")

        def get(t, k, ids=ids):
            return np.array([np.mean(t[j][k]) for j in ids])

        pick = rng.integers(0, len(ids), (10000, len(ids)))
        for metric, field in (
            ("error rate", "errors"),
            ("speaker similarity", "similarity"),
            ("DNSMOS", "dnsmos"),
            ("DNSMOS P.808", "p808"),
            ("UTMOS", "utmos"),
            ("duration ratio", "seconds"),
        ):
            if any(field not in t[j] for t in (a, b) for j in ids):
                continue
            x, y = get(a, field), get(b, field)
            if metric == "error rate":
                n = get(a, "length")
                value, boot = (y.sum() - x.sum()) / n.sum(), (y[pick].sum(1) - x[pick].sum(1)) / n[pick].sum(1)
                x, y = x.sum() / n.sum(), y.sum() / n.sum()
            elif metric == "duration ratio":
                value, boot = y.sum() / x.sum(), y[pick].sum(1) / x[pick].sum(1)
                x, y = x.mean(), y.mean()
            else:
                value, boot = (y - x).mean(), (y - x)[pick].mean(1)
                x, y = x.mean(), y.mean()
            lo, hi = np.quantile(boot, [0.025, 0.975])
            low, high = LIMITS[metric]
            unit, form = (100, "%") if metric == "error rate" else (1, "")
            kind = "ratio" if metric == "duration ratio" else "difference"
            verdict = "within the margin" if low <= lo and hi <= high else "NOT ESTABLISHED"
            print(
                f"  {metric:18s} upstream {x * unit:7.3f}{form}  engine {y * unit:7.3f}{form}  "
                f"{kind} {value * unit:+.3f} [{lo * unit:+.3f}, {hi * unit:+.3f}]  {verdict}"
            )


if __name__ == "__main__":
    if len(sys.argv) < 5:
        sys.exit(__doc__)
    main(*sys.argv[1:])
