"""Speed tables in Markdown: speedup.py UPSTREAM.json... --engine ENGINE.json [--load ENGINE_LOAD.json...]

UPSTREAM.json are results of `upstream.py speed`, the others of `service.py speed` and `service.py load`.

Sampling makes clips of different lengths from the same text.  Speed-ups therefore compare seconds per second of audio,
and they are those with a new voice, the slower case.  Upstream's times are those of the Python call, for Opus with an
ffmpeg call added; the engine's include HTTP, the upload and the encoding.
"""

import argparse
import json
import statistics

import workload

NAMES = {
    "short_zh": "Short sentence, Chinese",
    "short_en": "Short sentence, English",
    "medium_zh": "Long sentence, Chinese",
    "medium_en": "Long sentence, English",
    "long_zh": "Paragraph, Chinese",
    "": "{} sentences of the quality evaluation, mean",
}


def read(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def title(result: dict) -> str:
    parts = [name for name, key in (("vLLM", "vllm"), ("TensorRT", "trt"), ("fp16", "fp16")) if result[key]]
    return "Upstream, " + (" + ".join(parts) or "default")


def summary(rows: list[dict], case: str) -> tuple[float, float, float] | None:
    """seconds, seconds of audio, seconds per second of audio; medians of the repetitions of a benchmark sentence, or
    with an empty name the mean of the jobs of the quality evaluation.  None if these have not been measured, which is
    optional."""
    rows = [r for r in rows if (r["id"] == case if case else r["id"] not in workload.CASES)]
    if not rows:
        return None
    if case:
        seconds, audio = (statistics.median(r[k] for r in rows) for k in ("seconds", "audio"))
        return seconds, audio, statistics.median(r["seconds"] / r["audio"] for r in rows)
    seconds, audio = (statistics.mean(r[k] for r in rows) for k in ("seconds", "audio"))
    return seconds, audio, seconds / audio


def table(head: list[str], rows: list[list[str]]) -> None:
    print("\n| " + " | ".join(head) + " |\n| --- |" + " ---: |" * (len(head) - 1))
    for row in rows:
        print("| " + " | ".join(row) + " |")


def latency(systems: list[dict], engine: dict, encoding: str) -> None:
    rows, more = [], {r["id"] for r in engine["latency"]} - {*workload.CASES}
    for case, name in NAMES.items():
        new, known = (
            summary([r for r in engine["latency"] if (r["encoding"], r["voice"]) == (encoding, voice)], case)
            for voice in ("cold", "cached")
        )
        if not new:
            continue
        cells = []
        for s in systems:
            extra = 1 if encoding == "opus" else 0
            theirs = summary([r | {"seconds": r["seconds"] + extra * r["opus"]} for r in s["latency"]], case)
            cells.append(f"{theirs[0] * 1e3:,.0f} ms ({theirs[2] / new[2]:.1f}x)" if theirs else "")
        label = f"{name.format(len(more))}, {new[1]:.0f} s"
        rows.append([label, *cells, f"{new[0] * 1e3:,.0f} ms", f"{known[0] * 1e3:,.0f} ms"])
    print(f"\nTime per request, {encoding} (speed-up of the engine with a new voice)")
    table(["Text, length of the speech", *map(title, systems), "Engine, new voice", "Engine, known voice"], rows)


def load(systems: list[dict], engine: list[dict]) -> None:
    """Results of the same configuration may be spread over several files; the later ones count.  Upstream analyses the
    voice again for every request."""
    cells: dict[int, dict[str, str]] = {}
    for s in systems:
        for r in s.get("load", []):
            text = f"{r['audio'] / r['wall']:.1f} ({statistics.median(r['latency']):.2f} s)"
            cells.setdefault(r["clients"], {})[title(s)] = text
    for s in engine:
        for r in s["load"]:
            text = f"{r['audio'] / r['wall']:.1f} ({r['p50']:.2f} s)"
            cells.setdefault(r["clients"], {})[f"Engine, {s['voices']}"] = text
    heads = [*dict.fromkeys(title(s) for s in systems), *(f"Engine, {s['voices']}" for s in engine)]
    print("\nSeconds of speech per second (median time per request)")
    table(["Clients", *heads], [[str(n), *(cells[n].get(h, "") for h in heads)] for n in sorted(cells)])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("upstream", nargs="+")
    ap.add_argument("--engine", required=True)
    ap.add_argument("--load", nargs="+")
    args = ap.parse_args()
    results = [read(p) for p in args.upstream]
    for encoding in ("wav", "opus"):
        latency([r for r in results if r["latency"]], read(args.engine), encoding)
    if args.load:
        load(results, [read(p) for p in args.load])
