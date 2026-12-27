"""The text front end against upstream's, for texts of all kinds"""

import json
import os
import random
import re
import sys
from importlib.metadata import version

import pytest

from itts import cuda

from .conftest import MODEL, ROOT, UPSTREAM
from .garbage import cycles

ODD = [
    "", " ", "\n", "。", "！？", "...", "a", "你", "嗯", "1", "￥", "🙂", "🙂🙂", "你好🙂再见", "\u200b", "“”", "'",
    "——", "啊", "Mr.", "I'm", "it's", "What's up?", "naïve café", "HAI4", "ni3 hao3", "他说：“好的。”然后走了。",
    "“Yes.” “No.”", "《红楼梦》第3回", "3.14159", "2024-03-15", "10:30", "1/2", "50%", "100km/h", "$5", "¥8.8",
    "-3℃", "+86 13800138000", "A&B", "C++", "abc@example.com", "www.example.com", "https://example.com/a?b=c",
    "艾米莉·狄金森", "约翰-保罗·琼斯来了", "que4 shi2", "xun4 lian4", "lv4 se4", "JQX", "2007年", "1999",
    "第二十一", "二〇二四", "零", "〇", "AI技术", "GPT-4o", "iPhone15Pro", "CO2", "H₂O", "x²+y²=z²", "①②③", "Ⅳ",
    "ㄅㄆㄇ", "こんにちは", "안녕하세요", "Привет", "مرحبا", "é", "\ufeff你好", "你\u3000好", "a\tb",
    "你好\r\n再见", "?" * 30, "，" * 30, "哈" * 200, "word " * 150, "很长的句子没有标点" * 40, "a-b-c-" * 60,
    "1" * 40, "1,234,567.89", "１２３ＡＢＣ", "…", "。。。", "!!!", "？！", "~", "@", "#", "<pinyin_a>", "<n_a>",
    "[1]", "{x}", "\\", '"', "|",
]  # fmt: skip


@pytest.fixture(scope="module")
def upstream():
    """(TextTokenizer of upstream, the texts with which upstream tries it)"""
    source = os.path.join(UPSTREAM, "indextts", "utils", "front.py")
    if not (UPSTREAM and os.path.exists(source) and os.path.exists(f"{MODEL}/bpe.model")):
        pytest.skip("needs INDEXTTS_UPSTREAM and INDEXTTS_MODEL_DIR")
    sys.path.insert(0, UPSTREAM)
    from indextts.utils.front import TextNormalizer, TextTokenizer

    normalizer = TextNormalizer()
    normalizer.load()
    code = open(source, encoding="utf-8").read()
    cases = eval("[" + code[code.index("cases = [") + 9 : code.index("    # 测试分词器")])  # noqa: S307 - of the checkout
    return TextTokenizer(f"{MODEL}/bpe.model", normalizer), cases


def corpus() -> list[str]:
    from itts.text import _SAMPLES_EN, _SAMPLES_ZH

    path = ROOT / "benchmarks" / "jobs.jsonl"
    more = [json.loads(line)["text"] for line in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []
    return [*_SAMPLES_ZH, *_SAMPLES_EN, *more]


def made_up(n: int, seed: int = 0) -> list[str]:
    """Pieces of real sentences, numbers, dates and marks in any order"""
    r = random.Random(seed)
    zh, en = (
        "今天天气真不错我们一起去公园散步吧价格是温度大约在的了和人第年月日",
        "the price of about in on is meeting temperature miles hours section".split(),
    )
    numbers = [
        "3",
        "15",
        "2024",
        "1998",
        "0.5",
        "23.5",
        "1/4",
        "12:30",
        "9:05",
        "3:2",
        "50%",
        "$25.80",
        "¥99",
        "13800138000",
        "2024/03/15",
        "10-12",
        "007",
        "1,000",
        "-7",
        "101",
        "3℃",
        "5kg",
        "6.1英寸",
        "1st",
        "22nd",
    ]
    marks = [
        "，",
        "。",
        "！",
        "？",
        "、",
        ", ",
        ". ",
        "! ",
        "? ",
        "：",
        "；",
        "“",
        "”",
        "（",
        "）",
        " - ",
        "…",
        "—",
        " ",
        " ",
    ]
    out = []
    for i in range(n):
        words = []
        for _ in range(r.randint(3, 25)):
            kind = r.random()
            if kind < 0.5:
                words.append("".join(r.choices(zh, k=r.randint(1, 6))) if i % 2 else " " + r.choice(en) + " ")
            else:
                words.append(r.choice(numbers if kind < 0.75 else marks))
        out.append("".join(words))
    return out


def runs(n: int, seed: int = 0) -> list[str]:
    """Sentences that are too long, with a few marks at the places where it is decided how they are divided"""
    r = random.Random(seed)
    out = []
    for i in range(n):
        words = "今天天气真不错我们一起去公园散步吧" if i % 2 else ("the ", "price ", "is ", "meeting ", "hours ")
        run = r.choices(words, k=r.choice((3, 59, 60, 61, 119, 120, 121, 122, 250)))
        for _ in range(r.randint(0, 4)):
            place = r.choice((0, 1, 2, len(run) - 1, len(run), r.randint(0, len(run))))
            run.insert(place, r.choice((",", "-", "，", "—", "'", "”", "、", "...")))
        out.append("".join(run) + r.choice(("。", ". ", "?", "", ",", "'")) + "再见。" * r.randint(0, 1))
    return out


@pytest.mark.filterwarnings("ignore:The tokens length of sentence exceeds limit")
@pytest.mark.parametrize("kind", ["odd", "cases", "corpus", "made up", "runs"])
def test_against_upstream(front_end, upstream, kind):
    tokenizer, cases = upstream
    texts = {"odd": ODD, "cases": cases, "corpus": corpus(), "made up": made_up(300), "runs": runs(120)}[kind]
    different = []
    for text in texts:
        want = [tokenizer.convert_tokens_to_ids(s) for s in tokenizer.split_sentences(tokenizer.tokenize(text))]
        if front_end(text) != want or front_end(text) != want:  # the second time, from memory
            different.append(text)
    print(f"{len(texts)} texts; the library was asked {front_end.zh.asked} and {front_end.en.asked} times")
    assert len(texts) >= 12 and not different
    assert not (front_end.zh.own or front_end.en.own)  # otherwise this test proves nothing


@pytest.mark.filterwarnings("ignore:The tokens length of sentence exceeds limit")
def test_a_sentence_that_upstream_cannot_divide(front_end, upstream):
    """It begins with a dash, and its comma is just one token too far away: neither can be the end of a part"""
    tokenizer, _ = upstream
    for text in ("—" + "很长的句子没有标点" * 6 + "很长的句子，再见。", "- " + "word " * 118 + ", bye."):
        tokens = tokenizer.tokenize(text)
        assert tokens[1] == "-" and tokens[120] in (",", "▁,")
        with pytest.raises(RecursionError):
            tokenizer.split_sentences(tokens)
        parts = front_end(text)
        assert [i for p in parts for i in p] == tokenizer.convert_tokens_to_ids(tokens)
        assert len(parts) >= 2 and max(map(len, parts)) <= 120


def test_every_version_of_the_library_has_grammars_of_its_own(front_end):
    """Older ones use whatever files they find."""
    assert any(p.is_file() for p in (cuda.cache_dir() / "grammars" / version("WeTextProcessing")).rglob("*"))


def test_half_an_emoji_is_left_out(front_end):
    assert front_end("你好\ud83d，今天天气不错。") == front_end("你好，今天天气不错。") != []
    assert front_end("\ud83d") == front_end("") == []


def test_the_short_cuts_are_given_up_if_the_library_is_another_one(front_end, monkeypatch, caplog):
    from itts.text import Reader

    reader = Reader.__new__(Reader)
    reader.__dict__ |= front_end.zh.__dict__

    class Other:
        def __getattr__(self, name):
            return getattr(front_end.zh.library, name)

        def normalize(self, text):
            return front_end.zh.library.normalize(text) + "!"

    reader.library = Other()
    reader.check(["今天是3月5日。"])
    assert reader.own and "WeTextProcessing" in caplog.text and reader("今天是3月5日。").endswith("!")


def test_memory_is_limited(front_end):
    """What a transducer has remembered is counted, and forgotten if it becomes too much, which changes nothing"""
    from itts.text import Machine, _Frontier

    def entries(m):
        ways = sum(len(w) for f in (m.first, *m.known.values()) for step in f.next.values() for w in step[2])
        return ways + sum(len(a) for reads, ends in m.near.values() for a in (*reads.values(), ends))

    usual, small = front_end.zh.tagger, Machine(front_end.zh.library.tagger, most=10_000)
    forgotten = 0
    with cycles(lambda o: isinstance(o, _Frontier)) as found:
        for text in made_up(200):
            before = small.size
            assert small.run(text) == usual.run(text) and small.size == entries(small)
            forgotten += small.size < before
    assert forgotten >= 5 and not found  # nothing is left to the garbage collector


def test_every_token_has_its_number(front_end):
    sp = front_end.sp
    assert all(front_end.ids[sp.IdToPiece(i)] == i == sp.PieceToId(sp.IdToPiece(i)) for i in range(sp.GetPieceSize()))


def test_many_threads(front_end):
    """Requests are read in several threads"""
    import concurrent.futures as cf

    texts = made_up(60)
    want = [front_end(t) for t in texts]
    front_end.recent.clear()
    with cf.ThreadPoolExecutor(8) as pool:
        for _ in range(3):
            assert list(pool.map(front_end, texts)) == want


def test_results_belong_to_the_caller(front_end):
    a = front_end("你好，世界。")
    a[0].append(1)
    assert front_end("你好，世界。") != a and not re.search(r"\d", "".join(front_end.tokenize("你好，世界。")))
