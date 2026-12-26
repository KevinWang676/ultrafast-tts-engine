"""The programs that make tables of the measurements, and the tables of the README that come from them.  Nothing here
needs a GPU or the model."""

import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "docs/results"
UPSTREAM = sorted(RESULTS.glob("upstream_*.json"))
ENGINE = RESULTS / "engine_speed.json"


def run(program: str, *args) -> str:
    command = [sys.executable, str(ROOT / "benchmarks" / program), *map(str, args)]
    return subprocess.run(command, stdout=subprocess.PIPE, text=True, check=True).stdout


def tables(text: str) -> list[list[list[str]]]:
    """All tables in Markdown, as rows of cells"""
    found = re.findall(r"(?:^\|.*\n)+", text, re.M)
    return [[[cell.strip() for cell in row.split("|")[1:-1]] for row in table.splitlines()] for table in found]


def numbers(cells: list[str]) -> list[float]:
    return [float(n) for cell in cells for n in re.findall(r"\d+\.?\d*", cell)]


def test_speed_in_the_readme():
    """The README has the table for WAV as it is, the one for Opus and the one of the third computer as a sentence, and
    the one for many clients with fewer digits."""
    loads = [RESULTS / f"engine_load_{voices}.json" for voices in ("new", "known")]
    wav, opus, clients = tables(run("speedup.py", *UPSTREAM, "--engine", ENGINE, "--load", *loads))
    third, _ = tables(run("speedup.py", RESULTS / "third_upstream.json", "--engine", RESULTS / "third_speed.json"))
    readme = (ROOT / "README.md").read_text("utf-8")
    shown, sentences = {table[0][0]: table for table in tables(readme)}, " ".join(readme.split())
    assert [row[1:] for row in shown["Text, length of the speech"]] == [row[1:] for row in wav]
    times = [int(numbers(row)[-2]) for row in opus[2:]]
    assert f"As Opus, the same requests take {min(times)} to {max(times)} ms" in sentences
    assert shown["Clients"][0] == clients[0] and len(shown["Clients"]) == len(clients)
    for short, full in zip(shown["Clients"], clients):
        assert numbers(short) == pytest.approx(numbers(full), abs=0.55)
    factors = [numbers(row[1:2])[-1] for row in third[2:]]
    assert f"the engine was {min(factors):.0f} to {max(factors):.0f} times faster than upstream's default" in sentences


def test_speed_without_the_optional_sentences(tmp_path):
    def without(path: Path) -> Path:
        """As measured without --jobs"""
        result = json.loads(path.read_text("utf-8"))
        result["latency"] = [r for r in result["latency"] if "-" not in r["id"]]
        (tmp_path / path.name).write_text(json.dumps(result), "utf-8")
        return tmp_path / path.name

    upstream, engine = [without(p) for p in UPSTREAM], without(ENGINE)
    everything = tables(run("speedup.py", *UPSTREAM, "--engine", ENGINE))
    assert tables(run("speedup.py", *upstream, "--engine", engine)) == [rows[:-1] for rows in everything]
    for some, rows in zip(tables(run("speedup.py", *upstream, "--engine", ENGINE)), everything):
        (name, *theirs, new, known), complete = some[-1], rows[-1]
        assert some[:-1] == rows[:-1] and not any(theirs) and [name, new, known] == [complete[0], *complete[-2:]]


def test_report_of_a_single_language(tmp_path):
    jobs = [dict(id=f"zero_shot-zh-short-{i:04d}", mode="zero_shot", lang="zh", kind="short") for i in range(9)]
    values = dict(errors=1, length=20, similarity=0.8, dnsmos=3.0, p808=3.7, utmos=3.4, seconds=4.0)
    scores = {system: {f"{j['id']}.0.wav": values for j in jobs} for system in ("upstream", "engine")}
    (tmp_path / "jobs.jsonl").write_text("\n".join(map(json.dumps, jobs)), "utf-8")
    (tmp_path / "scores.json").write_text(json.dumps(scores), "utf-8")
    out = run("report.py", tmp_path / "jobs.jsonl", "upstream", "engine", tmp_path / "scores.json")
    assert re.findall(r"^(\S.*): 9 jobs$", out, re.M) == ["all", "zh", "zero_shot, zh, short"]
    assert out.count("jobs") == 3 and out.count("within the margin") == 3 * 6
