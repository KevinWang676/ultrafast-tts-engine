"""The text frontend against the unmodified upstream implementation (CV3_UPSTREAM = CosyVoice checkout).

Reference stack: upstream's text_normalize / split_paragraph, wetext and transformers' tokenizer.
"""

import concurrent.futures as cf
import json
import os
import random
import signal
import sys
import time
import types
from functools import partial
from pathlib import Path

import pytest

from cv3.text import HARD_LIMIT, TextFrontend, _Normalizers

from . import upstream as reference
from .conftest import ASSETS, MODEL

UPSTREAM, GRAMMARS = reference.ROOT, f"{ASSETS}/grammars"

HAND = [
    "今天天气真不错，我们一起去公园散步吧。",
    "2024年12月25日，气温是-3.5℃，湿度80%，风力3~4级。",
    "价格从¥1,299.00涨到了￥1599元，涨幅约23.1%。",
    "请拨打电话13800138000或400-820-8820转8001。",
    "他跑了42.195公里，用时2:03:59。",
    "会议在15:30开始，地点在3号楼201室（东门）。",
    "“你好！”她说，“今天是1/3的人来了吗？”",
    "“真的吗？”“当然！”",
    "第一章：绪论——关于AI的思考",
    "Hello world",
    "ABC公司的CEO说OK",
    "GPT-4 和 iPhone 15 Pro Max 哪个好？",
    "面积是25m²，体积是8m³。",
    "a - b 和 中文 - 英文",
    "网址是www.example.com，邮箱是abc@example.com",
    "！！！",
    "。",
    "，",
    "（）",
    "【】",
    "1",
    "0",
    "100000000",
    "３个苹果",
    "②",
    "The quick brown fox jumps over the lazy dog.",
    "It costs $1,234.56, or about 20% less than in 2019.",
    "Dr. Smith lives at 221B Baker St. on Jan 5th, 1999.",
    "Call me at 555-0123 at 7:45 p.m.!",
    '"Really?" she asked. "Yes!" he said.',
    "Wait... what?!",
    "e.g. 3x4=12; 5/8 of them",
    "x² + y³ = 25",
    "one\ntwo\n3 three",
    "Semi;colon:test",
    "...",
    "?!",
    "-",
    "$",
    "I have 007 apples and 1,000,000 oranges",
    "東京は2020年です。",
    "안녕하세요 123",
    "Привет, 42!",
    "¿Cómo estás? Tengo 3 gatos.",
    "😀 smile 3",
    "你好😀3个",
    "[laughter] 哈哈[breath]太好笑了",
    "<strong>重点</strong>来了",
    "[à][b]音素",
    "You are a helpful assistant.<|endofprompt|>你好",
    "以下是列表：\n1. 第一项\n2. 第二项\n3. 第三项",
    "温度  在   0 度",
    "　全角空格　测试１２３",
    "\t制表符\t",
    "3.14",
    "圆周率约为3.1415926。",
    "2023-01-15 08:30:00",
    "1:2",
    "比分是3:2",
    "5G网络、4K电视、3D打印",
    "人工智能正在深刻地改变我们的生活方式。" * 12,
    "This is a fairly long English sentence that should be split. " * 9,
    "没有标点的很长的中文文本" * 30,
    "逗号，" * 60,
]


def random_texts(n, seed=0):
    rng = random.Random(seed)
    zh = "的一是在不了有和人这中大为上个国我以要他时来用们生到作地于出就分对成会可主发年动同工也能下过子说产种面而方后多定行学法所民得经十三之进着等部度家电力里如水化高自二理起小物现实加量都两体制机当使点从业本去把性好应开它合还因由其些然前外天政四日那社义事平形相全表间样与关各重新线内数正心反你明看原又么利比或但质气第向道命此变条只没结解问意建月公无系军很情者最立代想已通并提直题党程展五果料象员革位入常文总次品式活设及管特件长求老头基资边流路级少图山统接知较将组见计别她手角期根论运农指"  # noqa: E501
    en = (
        "the quick brown fox jumps over lazy dog near river bank while many people watch from distance and wonder "
        "about price of tea in china today"
    ).split()
    num = [
        "{}",
        "{}.{}",
        "{}%",
        "${}",
        "¥{}",
        "{}:{:02d}",
        "{}/{}",
        "{}-{}",
        "{}年{}月{}日",
        "{}kg",
        "{}km/h",
        "{}℃",
        "{}th",
        "{},{:03d}",
        "第{}",
        "{}个",
        "+{}",
        "-{}",
        "{}°",
        "No.{}",
        "{}~{}",
        "{}x{}",
    ]
    punct_zh, punct_en, odd = (
        list("，。！？；：、“”（）《》…—·") + ["——", "……"],
        list(",.!?;:'\"()-/") + ["...", " - "],
        list("²³①½µ©™&*#@~^_|\\<>[]{}`=+") + [" ", "  ", "\n", "\t", "\u3000", "é", "ñ", "ü", "あ", "한", "🙂"],
    )
    out = []
    for _ in range(n):
        kind, parts = rng.choice(["zh", "en", "mix"]), []
        for _ in range(rng.choice([1, 3, 8, 25, 60])):
            r = rng.random()
            chinese = kind == "zh" or (kind == "mix" and rng.random() < 0.6)
            if r < 0.60:
                parts.append(
                    "".join(rng.choices(zh, k=rng.randint(1, 9)))
                    if chinese
                    else " ".join(rng.choices(en, k=rng.randint(1, 5))) + " "
                )
            elif r < 0.74:
                f = rng.choice(num)
                parts.append(
                    f.format(
                        *(
                            rng.choice(
                                [rng.randint(0, 9), rng.randint(0, 59), rng.randint(0, 10 ** rng.randint(1, 10))]
                            )
                            for _ in range(3)
                        )
                    )
                )
            elif r < 0.95:
                parts.append(rng.choice(punct_zh if chinese else punct_en))
            else:
                parts.append(rng.choice(odd))
        out.append("".join(parts))
    return out


@pytest.fixture(scope="module")
def pair():
    if not (UPSTREAM and MODEL):
        pytest.skip("needs CV3_UPSTREAM and CV3_MODEL")
    import modelscope

    modelscope.snapshot_download = lambda *a, **k: GRAMMARS
    reference.import_path()
    import re

    import inflect
    from cosyvoice.tokenizer.tokenizer import CosyVoice3Tokenizer
    from cosyvoice.utils import frontend_utils as fu
    from wetext import Normalizer

    tok, zh, en, inf = (
        CosyVoice3Tokenizer(f"{MODEL}/CosyVoice-BlankEN"),
        Normalizer(remove_erhua=False),
        Normalizer(),
        inflect.engine(),
    )

    def upstream(text):  # CosyVoiceFrontEnd.text_normalize(split=True), wetext branch
        if "<|" in text and "|>" in text or text == "":
            return [text]
        text = text.strip()
        lang = "zh" if fu.contains_chinese(text) else "en"
        if lang == "zh":
            text = fu.replace_blank(zh.normalize(text).replace("\n", ""))
            text = fu.remove_bracket(fu.replace_corner_mark(text).replace(".", "。").replace(" - ", "，"))
            text = re.sub(r"[，,、]+$", "。", text)
        else:
            text = fu.spell_out_number(en.normalize(text), inf)
        parts = fu.split_paragraph(
            text,
            partial(tok.encode, allowed_special="all"),
            lang,
            token_max_n=80,
            token_min_n=60,
            merge_len=20,
            comma_split=False,
        )
        return [p for p in parts if not fu.is_only_punctuation(p)]

    mine = TextFrontend(f"{MODEL}/CosyVoice-BlankEN", GRAMMARS)
    yield mine, upstream, tok
    mine.close()


def test_reference_transcription_is_current():
    """The `upstream` closure above re-states one method; make sure the original has not changed underneath it."""
    if not UPSTREAM:
        pytest.skip("needs CV3_UPSTREAM")
    import hashlib

    src = Path(UPSTREAM, "cosyvoice/cli/frontend.py").read_text()
    body = src[src.index("    def text_normalize") : src.index("    def frontend_sft")]
    assert hashlib.sha256(body.encode()).hexdigest()[:16] == "0e24fb247116e590"


def test_segments_and_tokens_match_upstream(pair):
    mine, upstream, tok = pair
    texts = HAND + random_texts(int(os.environ.get("CV3_TEXTS", 1200)))
    same = undefined = cut = 0
    for t in texts:
        try:
            ref = upstream(t)
        except Exception as e:  # upstream has no result for this input
            undefined += 1
            got = mine.segments(t)
            assert isinstance(got, list), (t, e)
            continue
        got = mine.segments(t, limit=10**9)
        assert got == ref, json.dumps({"text": t, "engine": got, "upstream": ref}, ensure_ascii=False, indent=1)
        if all(len(mine.encode(s)) <= HARD_LIMIT for s in ref):  # the engine's limit is the only intended difference
            assert mine.segments(t) == ref
        else:
            cut += 1
        for s in ref:
            assert mine.encode(s) == tok.encode(s), s
        same += 1
    print(f"{same} texts identical ({cut} of them beyond the engine's limit), {undefined} rejected by upstream")
    assert undefined < 0.05 * len(texts) and cut < 0.05 * len(texts)


def test_all_special_tokens_have_upstream_ids(pair):
    mine, _, tok = pair
    specials = tok.special_tokens["additional_special_tokens"]
    assert [mine.encode(s) for s in specials] == [tok.encode(s) for s in specials]
    assert all(len(mine.encode(s)) == 1 for s in specials)


def test_nothing_to_say(pair):
    mine, _, _ = pair
    for t in ("", "   ", "\n", "。", "！！！", "（）", "...", "“”", "——"):
        assert mine.segments(t) == []


def test_symbols_behind_a_cut_do_not_make_the_piece_long(pair):
    mine, _, _ = pair
    words = "今天我们一起去公园散步然后回家吃饭看电视聊天睡觉"
    for t in (words * 8 + "，" + "～" * 64, words * 8 + "？" * 50, words * 8 + "😂 " * 300, words * 8 + "。" * 900):
        got = mine.segments(t)
        assert "".join(got).startswith(words * 8) and all(len(mine.encode(s)) <= HARD_LIMIT + 8 for s in got)
        assert len(got) == 1 or words[:4] in got[-1]
    english = "and then we went to the park and walked around for a while " * 14
    assert [len(mine.segments(english + "😂 " * n)) for n in (0, 1, 80, 800)] == [1, 1, 1, 1]


def test_every_piece_gets_the_instructions_of_the_text(pair):
    from cv3.engine import Engine

    mine, _, _ = pair
    own, stub = "You are a helpful assistant. 请用广东话说。" * 5 + "<|endofprompt|>", types.SimpleNamespace(text=mine)
    for spoken in ("你好。", "今天天气很好，我们一起去公园散步吧。" * 40):
        pieces = Engine._pieces(stub, "cross_lingual", own + spoken, "", HARD_LIMIT)
        assert all(head == mine.encode(own) for head, _ in pieces)
        assert "".join(mine.tokenizer.decode(ids) for _, ids in pieces) == spoken


def test_half_an_emoji_is_left_out(pair):
    from cv3.engine import Engine

    whole, half = (
        Engine._pieces(types.SimpleNamespace(text=pair[0]), "zero_shot", "你好" + end, "嗯" + end, HARD_LIMIT)
        for end in ("", "\ud83d")
    )
    assert whole == half


def test_text_without_sentence_marks_is_cut(pair):
    """Upstream would try to speak all of it in one go; our cache is bounded.  Nothing may get lost."""
    mine, _, _ = pair
    for t in (
        "今天天气很好我们一起去公园散步吧" * 60,
        "春天来了，花儿开了，" * 90,
        "word " * 900,
        "a" * 5000,
        "<|endofprompt|>" + "你好，" * 700,
        "龘" * 700 + "。",
    ):
        got = mine.segments(t)

        def squeeze(s):
            return "".join(s.split()).rstrip("。.，,")

        assert len(got) > 1 and squeeze("".join(got)) == squeeze(t)
        assert all(len(mine.encode(s)) <= HARD_LIMIT + 2 for s in got), [len(mine.encode(s)) for s in got]


# ---- the processes that apply the grammars -------------------------------------------------------
DATE, SPOKEN = "今天是3月5日。", "今天是三月五日。"


@pytest.fixture
def normalize():
    if not Path(GRAMMARS).exists():
        pytest.skip("needs the grammars")
    n = _Normalizers(Path(GRAMMARS))
    yield n
    n.close()


def test_answers_belong_to_their_texts(normalize):
    texts = [("en", f"{i} apples") if i % 2 else ("zh", f"第{i}个苹果") for i in range(200)]
    alone = [normalize(*t) for t in texts]
    assert len(set(alone)) == 200 and alone[3:5] == ["three apples", "第四个苹果"]
    with cf.ThreadPoolExecutor(16) as pool:
        assert list(pool.map(lambda t: normalize(*t), texts)) == alone


def test_other_threads_run_during_the_normalisation(normalize):
    """Within this process, the library would stop them for the whole time."""
    normalize("zh", DATE)
    with cf.ThreadPoolExecutor(1) as pool:
        answer, turns = pool.submit(normalize, "zh", DATE * 500), 0
        while not answer.done():
            time.sleep(1e-3)
            turns += 1
    assert answer.result() == SPOKEN * 500 and turns > 20


def test_normalisation_survives_its_processes(normalize, monkeypatch):
    def everywhere(number):
        for process in normalize._idle.queue:
            process.send_signal(number)

    assert normalize("zh", DATE) == SPOKEN
    everywhere(signal.SIGKILL)
    assert [normalize("zh", DATE) for _ in range(3)] == [SPOKEN] * 3
    everywhere(signal.SIGINT)  # Ctrl-C: whether a request is still to be completed is up to the engine
    before = list(normalize._idle.queue)
    assert normalize("zh", DATE) == SPOKEN and before == list(normalize._idle.queue)

    monkeypatch.setattr(normalize, "SECONDS", 5)
    everywhere(signal.SIGSTOP)
    assert normalize("zh", DATE) == SPOKEN

    with monkeypatch.context() as m:
        m.setattr(normalize, "_command", [sys.executable, "-c", "print('nonsense', end='')"])
        everywhere(signal.SIGKILL)
        with pytest.raises(RuntimeError, match="failed twice"):
            normalize("zh", DATE)
        assert normalize("zh", "没有数字") == "没有数字"
    assert normalize("zh", DATE) == SPOKEN

    normalize.close()
    assert all(process.poll() is not None for process in normalize._idle.queue)
    assert normalize("zh", DATE) == SPOKEN  # nobody hangs who comes too late
