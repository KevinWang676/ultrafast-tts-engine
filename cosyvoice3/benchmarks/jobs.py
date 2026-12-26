"""Job list of the quality evaluation: jobs.py FLEURS_DIR WMT24.jsonl OUT.jsonl

Voices are recordings of the dev and test sets of FLEURS (archives unpacked next to the .tsv files, each into its own
folder), each with its transcript; texts are other FLEURS sentences and WMT24 segments.  Only texts without digits,
foreign letters and symbols are used, so that a recogniser's transcript can be compared with them directly.
"""

import csv
import json
import random
import re
import sys

SYSTEM, END = "You are a helpful assistant.", "<|endofprompt|>"
CLEAN = {"zh": re.compile(r"[\u4e00-\u9fff，。！？；：、]+"), "en": re.compile(r"[A-Za-z' ,.!?;:-]+")}
LENGTH = {"zh": len, "en": lambda t: len(t.split())}
SENTENCE, SHORT, LONG = (
    {"zh": (13, 110), "en": (8, 60)},
    {"zh": (4, 11), "en": (3, 7)},
    {"zh": (180, 420), "en": (110, 260)},
)
VOICES = 50
COUNTS = {"sentence": 240, "short": 40, "long": 20}  # zero-shot jobs per language
INSTRUCT = {
    "zh": ("请用非常开心的语气说这句话。", "请用低沉缓慢的语气说这句话。", "请用尽可能快地语速说一句话。"),
    "en": ("Please say this in a very happy tone.", "Please speak slowly and calmly.", "Please speak in a sad tone."),
}


def clean(lang: str, text: str) -> bool:
    letters = re.findall(r"[A-Za-z]+", text)
    return bool(CLEAN[lang].fullmatch(text)) and (lang == "zh" or not any(len(w) > 1 and w.isupper() for w in letters))


def between(lang: str, text: str, limits: dict) -> bool:
    lo, hi = limits[lang]
    return lo <= LENGTH[lang](text) <= hi


def main(fleurs: str, wmt: str, out: str) -> None:
    rng = random.Random(20261225)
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
            if transcript not in seen and 4 <= seconds <= 12 and clean(lang, transcript):
                seen.add(transcript)
                chosen.append((path, transcript))
        voices[lang] = chosen[:VOICES]
        spoken = {t for _, t in voices[lang]}
        documents: dict[str, list[str]] = {}
        for s in segments:
            if s["domain"] in ("news", "literary", "speech"):
                documents.setdefault(s["document_id"], []).append(
                    re.sub(r"\s+", "" if lang == "zh" else " ", s[field]).strip()
                )
        pool = sorted({t for _, t, _ in rows} - spoken) + sorted({t for d in documents.values() for t in d})
        pool = [t for t in pool if clean(lang, t)]
        parts = sorted({p.strip(" ") for t in pool for p in re.split(r"(?<=[。！？.!?])", t)})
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

    def add(mode: str, lang: str, kind: str, text: str, voice: tuple[str, str], prompt: str) -> None:
        jobs.append(
            dict(
                id=f"{mode}-{lang}-{kind}-{len(jobs):04d}",
                mode=mode,
                lang=lang,
                kind=kind,
                text=text,
                audio=voice[0],
                prompt_text=prompt,
                seed=len(jobs),
            )
        )

    for lang in ("zh", "en"):
        for kind, count in COUNTS.items():
            for i, text in enumerate(texts[lang][kind][:count]):
                voice = voices[lang][i % VOICES]
                add("zero_shot", lang, kind, text, voice, SYSTEM + END + voice[1])
        rest = texts[lang]["sentence"][COUNTS["sentence"] :]
        for i, text in enumerate(rest[:40]):
            add("instruct", lang, "sentence", text, voices[lang][i % VOICES], f"{SYSTEM} {INSTRUCT[lang][i % 3]}{END}")
        for i, text in enumerate(rest[40:80]):  # a voice of the other language
            add("cross_lingual", lang, "sentence", text, voices["en" if lang == "zh" else "zh"][i % VOICES], "")
    with open(out, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(j, ensure_ascii=False) + "\n" for j in jobs)
    count = {}
    for j in jobs:
        key = j["mode"], j["lang"], j["kind"]
        count[key] = count.get(key, 0) + 1
    print(len(jobs), "jobs:", count)


if __name__ == "__main__":
    main(*sys.argv[1:])
