"""Random texts through upstream's text front end and through this one, for as long as you like:

    python -m tests.random_texts SECONDS [SEED]

INDEXTTS_UPSTREAM and INDEXTTS_MODEL_DIR as in conftest.py.  Says for how many texts of every kind both give the same
tokens, and how many upstream cannot divide into sentences (see itts.text.split), and shows all that differ.
"""

import collections
import random
import re
import sys
import time

from itts import cuda
from itts.text import TextFrontEnd

from .conftest import MODEL, UPSTREAM
from .test_text import corpus, made_up, runs


def pieces(n: int, seed: int) -> list[str]:
    """Pieces of real sentences in any order"""
    r = random.Random(seed)
    parts = [p for text in corpus() for p in re.findall(r"[^，。！？,.!?]+[，。！？,.!?]*", text)]
    return ["".join(r.choices(parts, k=r.randint(1, 8))) for _ in range(n)]


def noise(n: int, seed: int) -> list[str]:
    """Rare characters, words, numbers, marks and letters"""
    r = random.Random(seed)
    words = sorted({w for text in corpus() for w in re.findall(r"[A-Za-z']+", text)})
    kinds = (
        lambda: chr(r.randrange(0x4E00, 0x9FA6)),
        lambda: r.choice(words) + " ",
        lambda: str(r.randrange(10 ** r.randint(1, 9))),
        lambda: r.choice("$¥%°/:-.,，。+=()&@#*年月日点分秒元℃"),
        lambda: "".join(r.choices("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ", k=r.randint(1, 12))),
    )
    return ["".join(make() for make in r.choices(kinds, (40, 15, 25, 15, 5), k=r.randint(10, 60))) for _ in range(n)]


def main() -> None:
    if len(sys.argv) < 2 or sys.argv[1].startswith("-"):
        sys.exit(__doc__)
    if not UPSTREAM:
        sys.exit("INDEXTTS_UPSTREAM has to name a checkout of upstream's branch master, see tests/conftest.py")
    seconds, seed = float(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 1
    sys.path.insert(0, UPSTREAM)
    from indextts.utils.front import TextNormalizer, TextTokenizer

    normalizer = TextNormalizer()
    normalizer.load()
    upstream = TextTokenizer(f"{MODEL}/bpe.model", normalizer)
    front_end = TextFrontEnd(f"{MODEL}/bpe.model", cuda.cache_dir() / "grammars")
    count: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    start, batch = time.monotonic(), 0
    while time.monotonic() - start < seconds:
        batch += 1
        for make in (pieces, made_up, runs, noise):
            for text in make(10, 1000 * seed + batch):
                have = front_end(text)
                try:
                    sentences = upstream.split_sentences(upstream.tokenize(text))
                    outcome = "same" if have == [upstream.convert_tokens_to_ids(s) for s in sentences] else "different"
                except RecursionError:
                    outcome = "upstream does not end" if have else "nothing here, and upstream does not end"
                count[make.__name__][outcome] += 1
                if outcome not in ("same", "upstream does not end"):
                    print(f"{outcome}: {text!r}", flush=True)
    for name, c in count.items():
        print(f"seed {seed}, {name}: {c.total()} texts: " + ", ".join(f"{n} {k}" for k, n in c.items()), flush=True)


if __name__ == "__main__":
    main()
