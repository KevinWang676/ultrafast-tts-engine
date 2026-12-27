"""Speed tables in Markdown: speedup.py --engine ENGINE.json... --upstream NAME=RESULT.json[,RESULT.json...]...

All files are results of `service.py speed` and `service.py load`, with the same requests for all systems.  The speed-up
is the ratio of the seconds that a second of speech takes, over all requests of a cell: the systems draw the same random
numbers, but now and then a sentence becomes a little longer in one of them.
"""

import argparse
import json
import statistics

NAMES = {
    "short_zh": "Short sentence, Chinese",
    "short_en": "Short sentence, English",
    "medium_zh": "Long sentence, Chinese",
    "medium_en": "Long sentence, English",
    "fusion2_zh": "Fusion of 2 voices, Chinese",
    "fusion2_en": "Fusion of 2 voices, English",
    "fusion5_zh": "Fusion of 5 voices, Chinese",
    "few_zh": "Three sentences, Chinese",
    "long_zh": "Paragraph, Chinese",
    "long_en": "Paragraph, English",
    "longer_zh": "500 characters, Chinese",
}


def read(paths: list[str]) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {"latency": [], "load": []}
    for path in paths:
        with open(path, encoding="utf-8") as f:
            for key, rows in json.load(f).items():
                out[key] += rows
    return out


def table(head: list[str], rows: list[list[str]]) -> None:
    print("\n| " + " | ".join(head) + " |\n| --- |" + " ---: |" * (len(head) - 1))
    for row in rows:
        print("| " + " | ".join(row) + " |")


def latency(systems: dict[str, dict], engine: dict, encoding: str) -> None:
    def cell(result: dict, case: str, voice: str) -> tuple[float, float, float] | None:
        """median milliseconds, mean seconds of speech, seconds per second of speech"""
        rows = [r for r in result["latency"] if (r["id"], r["encoding"], r["voice"]) == (case, encoding, voice)]
        if not rows:
            return None
        audio = sum(r["audio"] for r in rows)
        return (
            statistics.median(r["seconds"] for r in rows) * 1e3,
            audio / len(rows),
            sum(r["seconds"] for r in rows) / audio,
        )

    rows = []
    for case, name in NAMES.items():
        new, known = cell(engine, case, "new"), cell(engine, case, "known")
        cells = []
        for result in systems.values():
            theirs = cell(result, case, "new")
            cells.append(
                theirs and f"{theirs[0]:,.0f} ms ({theirs[2] / new[2]:.1f}x, {theirs[2] / known[2]:.1f}x)" or ""
            )
        rows.append([f"{name}, {new[1]:.0f} s", *cells, f"{new[0]:,.0f} ms", f"{known[0]:,.0f} ms"])
    print(f"\nMedian time per request, {encoding} (speed-up of the engine with a new voice, with a known one)")
    table(["Text, length of the speech", *systems, "Engine, new voice", "Engine, known voice"], rows)


def load(systems: dict[str, dict], engine: dict) -> None:
    def cells(result: dict, voice: str) -> dict[int, dict]:
        return {r["clients"]: r for r in result["load"] if r["voice"] == voice}

    ours, known = cells(engine, "new"), cells(engine, "known")
    rows = []
    for clients, mine in sorted(ours.items()):
        row = [str(clients)]
        for result in systems.values():
            r = cells(result, "new").get(clients)
            factor = r and (mine["audio"] / mine["wall"]) / (r["audio"] / r["wall"])
            row.append(r and f"{r['requests'] / r['wall']:.2f}/s, {r['p50'] * 1e3:,.0f} ms ({factor:.1f}x)" or "")
        for r in (mine, known.get(clients)):
            row.append(r and f"{r['requests'] / r['wall']:.1f}/s, {r['p50'] * 1e3:,.0f} ms" or "")
        rows.append(row)
    print("\nRequests per second and median time per request (speed-up: seconds of speech per second, new voices)")
    table(["Clients", *systems, "Engine, new voices", "Engine, known voices"], rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--engine", nargs="+", required=True)
    ap.add_argument("--upstream", nargs="+", required=True)
    args = ap.parse_args()
    mine = read(args.engine)
    theirs = {name: read(paths.split(",")) for name, paths in (u.split("=", 1) for u in args.upstream)}
    for encoding in dict.fromkeys(r["encoding"] for r in mine["latency"]):
        latency({n: r for n, r in theirs.items() if r["latency"]}, mine, encoding)
    if mine["load"]:
        load({n: r for n, r in theirs.items() if r["load"]}, mine)
