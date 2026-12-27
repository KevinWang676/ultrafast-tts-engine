"""Job list of the quality evaluation: jobs.py FLEURS_DIR WMT24.jsonl OUT.jsonl [--without SENTENCES.json ...]

Voices are recordings of the dev and test sets of FLEURS (archives unpacked next to the .tsv files, each into its own
folder); texts are other FLEURS sentences and WMT24 segments.  Only texts without digits, foreign letters and symbols
are used, so that a recogniser's transcript can be compared with them directly.  --without: lists of the training, their
texts are not used.
"""

import argparse
import csv
import json
import random
import re

CLEAN = {"zh": re.compile(r"[\u4e00-\u9fff，。！？；：、]+"), "en": re.compile(r"[A-Za-z' ,.!?;:-]+")}
LENGTH = {"zh": len, "en": lambda t: len(t.split())}
SENTENCE, SHORT, LONG = (
    {"zh": (13, 110), "en": (8, 60)},
    {"zh": (4, 11), "en": (3, 7)},
    {"zh": (110, 420), "en": (70, 260)},
)
VOICES = 50
COUNTS = {"sentence": 160, "short": 40, "long": 20}  # jobs with a single voice per language
FUSIONS, OTHERS = 110, 40  # with several voices, and with a voice of the other language


def clean(lang: str, text: str) -> bool:
    letters = re.findall(r"[A-Za-z]+", text)
    return bool(CLEAN[lang].fullmatch(text)) and (lang == "zh" or not any(len(w) > 1 and w.isupper() for w in letters))


def between(lang: str, text: str, limits: dict) -> bool:
    lo, hi = limits[lang]
    return lo <= LENGTH[lang](text) <= hi


def main(fleurs: str, wmt: str, out: str, without: set[str]) -> None:
    rng = random.Random(20261226)
    with open(wmt, encoding="utf-8") as f:
        segments = [json.loads(line) for line in f]
    voices, texts = {}, {}
    for lang, folder, field in (("zh", "cmn_hans_cn", "target"), ("en", "en_us", "source")):
        rows = []
        for split in ("dev", "test"):
            with open(f"{fleurs}/{folder}/{split}.tsv", encoding="utf-8") as f:
                rows += [
                    (f"{fleurs}/{folder}/{split}/{split}/{r[1]}", r[2].strip(), int(r[5]) / 16000)
                    for r in csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE)
                ]
        rng.shuffle(rows)
        seen, chosen = set(), []
        for path, transcript, seconds in rows:
            if transcript not in seen and 4 <= seconds <= 12:
                seen.add(transcript)
                chosen.append((path, transcript))
        voices[lang] = [path for path, _ in chosen[:VOICES]]
        spoken = {t for _, t in chosen[:VOICES]} | without
        documents: dict[str, list[str]] = {}
        for s in segments:
            if s["domain"] in ("news", "literary", "speech"):
                documents.setdefault(s["document_id"], []).append(
                    re.sub(r"\s+", "" if lang == "zh" else " ", s[field]).strip()
                )
        pool = sorted({t for _, t, _ in rows} - spoken) + sorted({t for d in documents.values() for t in d} - spoken)
        pool = [t for t in pool if clean(lang, t)]
        parts = sorted({p.strip(" ") for t in pool for p in re.split(r"(?<=[。！？.!?])", t)} - spoken)
        joined = []
        for d in documents.values():  # consecutive clean segments of a document make a long text
            run = ""
            for t in [*d, "0"]:
                if clean(lang, t):
                    run += t if lang == "zh" else (" " if run else "") + t
                    if LENGTH[lang](run) >= LONG[lang][0]:
                        joined.append(run)
                        run = ""
                else:
                    run = ""
        texts[lang] = {
            "sentence": [t for t in pool if between(lang, t, SENTENCE)],
            "short": [t for t in parts if between(lang, t, SHORT)],
            "long": [t for t in joined if between(lang, t, LONG)],
        }
        for kind in texts[lang].values():
            rng.shuffle(kind)
    jobs = []

    def add(mode: str, lang: str, kind: str, text: str, recordings: list[str]) -> None:
        name = f"{mode}-{lang}-{kind}-{len(jobs):04d}"
        jobs.append(dict(id=name, mode=mode, lang=lang, kind=kind, text=text, audio=recordings, seed=len(jobs)))

    for lang, other in (("zh", "en"), ("en", "zh")):
        for kind, count in COUNTS.items():
            for i, text in enumerate(texts[lang][kind][:count]):
                add("single", lang, kind, text, [voices[lang][i % VOICES]])
        rest = texts[lang]["sentence"][COUNTS["sentence"] :]
        for i, text in enumerate(rest[:FUSIONS]):
            add("fusion", lang, "sentence", text, rng.sample(voices[lang], (2, 2, 3, 3, 4, 5)[i % 6]))
        for i, text in enumerate(rest[FUSIONS : FUSIONS + OTHERS]):
            add("other", lang, "sentence", text, [voices[other][i % VOICES]])
    with open(out, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(j, ensure_ascii=False) + "\n" for j in jobs)
    count = {}
    for j in jobs:
        key = j["mode"], j["lang"], j["kind"]
        count[key] = count.get(key, 0) + 1
    print(len(jobs), "jobs:", count)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("fleurs", "wmt24", "out"):
        ap.add_argument(name)
    ap.add_argument("--without", nargs="*", default=[])
    args = ap.parse_args()
    used = set()
    for path in args.without:
        with open(path, encoding="utf-8") as f:
            used |= {row[1] for row in json.load(f)}
    main(args.fleurs, args.wmt24, args.out, used)
