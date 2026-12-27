"""Text front end: what IndexTTS makes of a text (WeTextProcessing, SentencePiece, division into sentences), in a small
part of the time.

Nearly all of upstream's time goes into WeTextProcessing, which composes a text with two large transducers and looks for
the shortest path.  `Machine` walks through the same transducers without composing anything, and remembers its steps.
The result is the same: where the best way through a transducer is not clearly better than one with another output, the
text goes to WeTextProcessing itself.
"""

from __future__ import annotations

import logging
import math
import os
import re
import threading
from collections import OrderedDict
from importlib.metadata import version
from pathlib import Path

log = logging.getLogger(__name__)
SLACK = 0.5  # ways are kept if they cost this much more than the best one
NEAR = 16  # units in the last place of single precision: costs closer than this count as the same
INFINITE = float("inf")


class _Frontier:
    """The states in which a transducer can be right behind some text, what it has cost to get there (above the cheapest
    one), and the steps from here.  ends: the ways to the end of the transducer if the text ends here, as in a step"""

    __slots__ = ("states", "costs", "next", "ends")

    def __init__(self, states, costs, ends):
        self.states, self.costs, self.ends, self.next = states, costs, ends, {}


class Machine:
    """The best way through a weighted transducer (an Fst of pynini).

    Behind most characters it does not matter what came before them, so the transducer gets into few different
    frontiers, and a step from one to the next has to be computed only once.  A step is (frontier, cost, ways): ways[j]
    are the ways to state j of the new frontier, the best one first, each one as (cost above that of the best one, state
    of the old frontier, output).  OpenFst adds up costs in single precision, so which one of two ways of nearly the
    same cost it takes depends on roundings.  `run` returns None if such ways differ in their output."""

    def __init__(self, fst, most: int = 400_000):
        """most: what it remembers, in ways and arcs, of which each one takes about 200 bytes.  Then it starts anew"""
        self.eps, self.arcs, self.final, self.most = [], [], [], most
        for s in fst.states():
            eps, arcs = [], {}
            for a in fst.arcs(s):
                arc = (bytes((a.olabel,)) if a.olabel else b"", float(a.weight), a.nextstate)
                if a.ilabel:
                    arcs.setdefault(a.ilabel, []).append(arc)
                else:
                    eps.append(arc)
            self.eps.append(eps)
            self.arcs.append(arcs)
            self.final.append(float(fst.final(s)))
        self.known: dict[tuple, _Frontier] = {}
        self.near: dict[int, tuple] = {}  # see `_around`
        self.start, self.lock = fst.start(), threading.Lock()
        self._forget()

    def _forget(self):
        """Bit by bit, so that other threads get their turn in between.  The frontiers refer to each other: without
        `clear` they would have to wait for the garbage collector"""
        while self.known:
            self.known.popitem()[1].next.clear()
        while self.near:
            self.near.popitem()
        self.size = 0  # ways and arcs
        self.first = _Frontier((self.start,), (0.0,), self._ends((self.start,), (0.0,)))

    @staticmethod
    def _add(ways: dict, state: int, way, cost: float) -> bool:
        """Notes a way to a state, unless a better one with the same output is known or it is too expensive"""
        have = ways.get(state)
        if have is None:
            ways[state] = {way: cost}
            return True
        if have.get(way, INFINITE) <= cost + 1e-9:
            return False
        best = min(have.values())
        if cost > best + SLACK:
            return False
        have[way] = cost
        if cost < best:
            for w in [w for w, c in have.items() if c > cost + SLACK]:
                del have[w]
        if len(have) > 256:
            raise OverflowError
        return True

    def _around(self, state: int) -> tuple[dict, list]:
        """What can be read next in `state` or anywhere that can be reached from there without reading: {byte: [(output,
        cost, new state)]}, and the ways to the end: [(output, cost)]"""
        have = self.near.get(state)
        if have is not None:
            return have
        ways = {state: {b"": 0.0}}
        todo = [state]
        while todo:
            s = todo.pop()
            for out, w, n in self.eps[s]:
                changed = False
                for o, c in list(ways[s].items()):
                    changed |= self._add(ways, n, o + out, c + w)
                if changed and self.eps[n]:
                    todo.append(n)
        reads: dict[int, list] = {}
        ends = []
        for s, outs in ways.items():
            for b, arcs in self.arcs[s].items():
                reads.setdefault(b, []).extend((o + out, c + w, n) for out, w, n in arcs for o, c in outs.items())
            if self.final[s] < INFINITE:
                ends += [(o, c + self.final[s]) for o, c in outs.items()]
        have = self.near[state] = (reads, ends)
        self.size += sum(map(len, reads.values())) + len(ends)
        return have

    def _ends(self, states, costs) -> tuple:
        ends: dict = {}
        for i, (s, c) in enumerate(zip(states, costs)):
            for o, w in self._around(s)[1]:
                self._add(ends, 0, (i, o), c + w)
        if not ends:
            return ()
        best = min(ends[0].values())
        return tuple(sorted((c - best, i, o) for (i, o), c in ends[0].items()))

    def _step(self, f: _Frontier, unit: str):
        ways = {s: {(i, b""): c} for i, (s, c) in enumerate(zip(f.states, f.costs))}
        try:
            for b in unit.encode():
                new: dict = {}
                for s, have in ways.items():
                    for out, w, n in self._around(s)[0].get(b, ()):
                        for (i, o), c in have.items():
                            self._add(new, n, (i, o + out), c + w)
                ways = new
            if not ways:
                return None
            states = tuple(sorted(ways))
            costs = [min(ways[s].values()) for s in states]
            low = min(costs)
            costs = [c - low for c in costs]
            key = states, tuple(round(c * 1e6) for c in costs)
            new = self.known.get(key)
            if new is None:
                new = self.known[key] = _Frontier(states, tuple(costs), self._ends(states, costs))
        except OverflowError:
            return None
        return (
            new,
            low,
            [tuple(sorted((v - c - low, i, o) for (i, o), v in ways[s].items())) for s, c in zip(states, costs)],
        )

    def _learn(self, f: _Frontier, unit: str):
        with self.lock:
            step = f.next.get(unit)
            if step is None:
                step = self._step(f, unit)
                if step is not None:
                    f.next[unit] = step
                    self.size += sum(map(len, step[2]))
            return step

    def walk(self, units):
        """(steps, distance within which costs count as the same), or None if there is no way through"""
        if self.size > self.most:
            with self.lock:
                self._forget()
        f, cost, steps = self.first, 0.0, []
        add = steps.append
        for u in units:
            step = f.next.get(u) or self._learn(f, u)
            if step is None:
                return None
            f = step[0]
            cost += step[1]
            add(step)
        near = NEAR * 2.0 ** (math.floor(math.log2(max(abs(cost), 1.0))) - 23)
        return (steps, f.ends, near) if f.ends and near <= SLACK else None

    def run(self, units, same=None) -> str | None:
        """The output for the text, given in pieces.  None: there is none, or the transducer itself has to decide.
        same(output, another one): whether it does not matter which one of them it takes"""
        have = self.walk(units)
        if have is None:
            return None
        steps, ends, near = have
        if len(ends) > 1 and ends[1][0] <= near:
            return self._settle(steps, ends, near, same)
        _, j, o = ends[0]
        out = [o]
        add = out.append
        for s in reversed(steps):
            ways = s[2][j]
            if len(ways) > 1 and ways[1][0] <= near:
                return self._settle(steps, ends, near, same)
            _, j, o = ways[0]
            add(o)
        out.reverse()
        return b"".join(out).decode()

    @staticmethod
    def _settle(steps, ends, near, same) -> str | None:
        """The output if it does not matter which one of the ways that cost about the same is taken"""
        need = [{j for c, j, _ in ends if c <= near}]
        for s in reversed(steps):
            need.append({i for j in need[-1] for c, i, _ in s[2][j] if c <= near})
        need.reverse()
        _, j, tail = ends[0]
        best, tails = [j], [tail]  # states of the best way, and what comes behind them
        for s in reversed(steps):
            _, j, o = s[2][j][0]
            tail = o + tail
            best.append(j)
            tails.append(tail)
        best.reverse()
        tails.reverse()
        whole, text = tails[0].decode(), {i: b"" for i in need[0]}
        for n, s in enumerate(steps):
            new = {}
            for j in need[n + 1]:
                ways = s[2][j]
                own = new[j] = text[ways[0][1]] + ways[0][2]
                for c, i, o in ways[1:]:
                    if c > near:
                        break
                    if (other := text[i] + o) != own and (
                        same is None or j != best[n + 1] or not same(whole, (other + tails[n + 1]).decode())
                    ):
                        return None
            text = new
        for c, j, o in ends[1:]:
            if c <= near and (other := (text[j] + o).decode()) != whole and (same is None or not same(whole, other)):
                return None
        return whole


_TOKEN = re.compile(r'[A-Za-z_]+ \{(?: [A-Za-z_]+: "(?:[^"\\]|\\.)*")+ \}(?: |$)', re.DOTALL)


class Reader:
    """`normalize` of a normaliser of WeTextProcessing: tags the parts of a text, sorts the fields of every part, spells
    them out"""

    def __init__(self, library):
        self.library, self.tagger, self.verbalizer = library, Machine(library.tagger), Machine(library.verbalizer)
        self.sorted: dict[str, str] = {}
        self.asked = [0, 0]  # how often the library itself had to do everything, or the second half
        self.own = False  # whether it always does

    def _sort(self, token: str) -> str:
        if hasattr(self.library, "token_parser"):
            parser = self.library.token_parser()
        else:
            from tn.token_parser import TokenParser

            parser = TokenParser(self.library.ordertype)
        if len(self.sorted) > 100_000:
            self.sorted.clear()
        s = self.sorted[token] = parser.reorder(token)
        return s

    def _parts(self, tagged: str) -> list[str] | None:
        parts, at = [], 0
        for m in _TOKEN.finditer(tagged):
            if m.start() != at:
                return None
            at, token = m.end(), m.group().rstrip(" ")
            parts.append((self.sorted.get(token) or self._sort(token)) + " ")
        if at != len(tagged) or not parts:
            return None
        parts[-1] = parts[-1][:-1]
        return parts

    def _spell(self, parts: list[str]) -> str:
        """The second half by the library: some parts can be spelled in several ways of the same cost (2007: two
        thousand seven, twenty oh seven)"""
        from pynini import accep, escape, shortestpath
        from tn import processor

        self.asked[1] += 1
        lattice = accep(escape("".join(parts))) @ self.library.verbalizer
        if hasattr(processor, "_UniqueOutputPathStream"):
            return processor._UniqueOutputPathStream(lattice).pop().text
        return shortestpath(lattice, nshortest=1, unique=True).string()

    def check(self, texts) -> None:
        """The short cuts were tested with some versions of WeTextProcessing.  If there is one that does anything else,
        it does the work itself"""
        for text in texts:
            try:
                same = self(text) == self.library.normalize(text)
            except Exception:
                same = False
            if not same:
                log.warning(
                    "this version of WeTextProcessing differs from those that are known, so its own code is used, "
                    "which is slower: %r",
                    text,
                )
                self.own = True
                return

    def __call__(self, text: str) -> str:
        if not text:
            return ""
        if self.own:
            return self.library.normalize(text)
        spoken: dict[str, str | None] = {}

        def spell(tagged):
            if tagged not in spoken:
                parts = self._parts(tagged)
                spoken[tagged] = parts and self.verbalizer.run(parts)
            return spoken[tagged]

        tagged = self.tagger.run(text, same=lambda a, b: spell(a) is not None and spell(a) == spell(b))
        if tagged:
            out = spell(tagged)
            if out is None and (parts := self._parts(tagged)):
                out = self._spell(parts)
            if out is not None:
                return out
        self.asked[0] += 1
        return self.library.normalize(text)


# ---- the rest is upstream's (indextts/utils/front.py, common.py; Apache License 2.0), arranged for speed only --------
_MARKS = {
    "：": ",", "；": ",", ";": ",", "，": ",", "。": ".", "！": "!", "？": "?", "\n": " ", "·": "-", "、": ",",
    "...": "…", ",,,": "…", "，，，": "…", "……": "…", "“": "'", "”": "'", '"': "'", "‘": "'", "’": "'",
    "（": "'", "）": "'", "(": "'", ")": "'", "《": "'", "》": "'", "【": "'", "】": "'", "[": "'", "]": "'",
    "—": "-", "～": "-", "~": "-", "「": "'", "」": "'", ":": ",",
}  # fmt: skip
_MARKS_ZH = {"$": ".", **_MARKS}
_FIND, _FIND_ZH = (re.compile("|".join(map(re.escape, m))) for m in (_MARKS, _MARKS_ZH))
_PINYIN = re.compile(
    r"(?<![a-z])((?:[bpmfdtnlgkhjqxzcsryw]|[zcs]h)?(?:[aeiouüv]|[ae]i|u[aio]|ao|ou|i[aue]|[uüv]e|[uvü]ang?|uai|[aeiuv]n|[aeio]ng|ia[no]|i[ao]ng)|ng|er)([1-5])",
    re.IGNORECASE,
)
_NAME = re.compile(r"[\u4e00-\u9fff]+(?:[-·—][\u4e00-\u9fff]+){1,2}", re.IGNORECASE)
_IS = re.compile(r"(what|where|who|which|how|t?here|it|s?he|that|this)'s", re.IGNORECASE)
_EMAIL = re.compile(r"^[a-zA-Z0-9]+@[a-zA-Z0-9]+\.[a-zA-Z]+$")
_CHINESE, _LATIN = re.compile(r"[\u4e00-\u9fff]"), re.compile(r"[a-zA-Z]")
_JQX = re.compile(r"([jqx])[uü](n|e|an)*(\d)", re.IGNORECASE)
_CJK = re.compile(
    r"([\u1100-\u11ff\u2e80-\ua4cf\ua840-\uD7AF\uF900-\uFAFF\uFE30-\uFE4F\uFF65-\uFFDC\U00020000-\U0002FFFF])"
)
_ENDS = (".", "!", "?", "▁.", "▁?", "▁...")
MOST_TOKENS = 120  # in a sentence


def _chinese(text: str) -> bool:
    return (
        bool(_CHINESE.search(text))
        or not _LATIN.search(text)
        or _EMAIL.match(text) is not None
        or bool(_PINYIN.search(text))
    )


def _pinyin(p: str) -> str:
    """ju -> jv, que -> qve, xün -> xvn"""
    return p if p[0] not in "jqxJQX" else _JQX.sub(r"\g<1>v\g<2>\g<3>", p).upper()


def split(tokens: list[str], ends=_ENDS, most: int = MOST_TOKENS) -> list[list[str]]:
    """TextTokenizer.split_sentences_by_token, oddities included: a quotation mark behind the end of a sentence belongs
    to both.  There is one difference: if neither commas nor hyphens help with a sentence that is too long, upstream
    tries them in turn without end, and the request fails"""
    if not tokens:
        return []
    sentences, cur = [], []
    for i, t in enumerate(tokens):
        cur.append(t)
        if len(cur) <= most:
            if t in ends and len(cur) > 2:
                if i < len(tokens) - 1 and tokens[i + 1] in ("'", "▁'"):
                    cur.append(tokens[i + 1])
                sentences.append(cur)
                cur = []
            continue
        if "," not in ends and "-" not in ends and ("," in cur or "▁," in cur):
            sentences += split(cur, (",", "▁,"), most)
        elif "-" not in ends and "-" in cur:
            sentences += split(cur, ("-",), most)
        else:
            sentences += [cur[j : j + most] for j in range(0, len(cur), most)]
        cur = []
    if cur:
        sentences.append(cur)
    merged: list[list[str]] = []
    for s in sentences:
        if not s:
            continue
        if merged and len(merged[-1]) + len(s) <= most:
            merged[-1] = merged[-1] + s
        else:
            merged.append(s)
    return merged


_SAMPLES_ZH = (
    "今天是2024年3月15日，星期五，气温23.5℃，湿度60%。",
    "请在上午9:30之前拨打010-12345678，或者13800138000。",
    "一共3件，每件¥25.80，打8.5折，省了1/4，比分是3:2。",
    "他跑了42.195公里，用了2小时15分30秒，排名第1。",
    "iPhone 15 Pro的价格是$999，重量187g，屏幕6.1英寸。",
    "这个API的QPS从100提升到了2000，延迟降低了50%~60%。",
    "你好，很高兴见到你！我们一起去吃饭吧？",
)
_SAMPLES_EN = (
    "On March 15, 2024, at 9:30 a.m., Dr. Smith paid $25.80 for 3 books.",
    "The meeting is on 2024/03/15 in room 101, call 555-123-4567 for details.",
    "He ran 26.2 miles in 2 hours, which is 1/4 faster than the 10th runner.",
    "The temperature rose by 3.5 degrees, about 20% more than in 1998.",
    "Hello, it's nice to meet you! Shall we go for dinner?",
)


class TextFrontEnd:
    """text -> the ids of the tokens of every sentence that is synthesised by itself"""

    def __init__(self, bpe_model: str | Path, cache_dir: str | Path, keep: int = 1024):
        from sentencepiece import SentencePieceProcessor
        from tn.chinese.normalizer import Normalizer as Chinese
        from tn.english.normalizer import Normalizer as English

        logging.getLogger("wetext").propagate = False  # it writes its lines by itself
        cache_dir = Path(cache_dir, version("WeTextProcessing"))  # some do not notice that another one made the files
        os.makedirs(cache_dir, exist_ok=True)
        self.zh = Reader(
            Chinese(cache_dir=str(cache_dir), remove_interjections=False, remove_erhua=False, overwrite_cache=False)
        )
        self.en = Reader(English(overwrite_cache=False))
        self.sp = SentencePieceProcessor(model_file=str(bpe_model))
        self.ids = {self.sp.IdToPiece(i): i for i in range(self.sp.GetPieceSize())}
        self.keep, self.recent = keep, OrderedDict()
        self.lock = threading.Lock()
        self.zh.check(_SAMPLES_ZH)
        self.en.check(_SAMPLES_EN)

    def normalize(self, text: str) -> str:
        if not _chinese(text):
            text = _IS.sub(r"\1 is", text)
            try:
                out = self.en(text)
            except Exception:
                log.warning("the text cannot be normalised", exc_info=True)
                out = text
            return _FIND.sub(lambda m: _MARKS[m.group()], out)
        text = _IS.sub(r"\1 is", text).rstrip()
        # Pinyin with tones and foreign names do not go through the normaliser
        pinyin = list(dict.fromkeys("".join(p) for p in _PINYIN.findall(text)))
        for i, p in enumerate(pinyin):
            text = text.replace(p, f"<pinyin_{chr(97 + i)}>")
        names = list(dict.fromkeys(_NAME.findall(text)))
        for i, n in enumerate(names):
            text = text.replace(n, f"<n_{chr(97 + i)}>")
        try:
            out = self.zh(text)
        except Exception:
            log.warning("the text cannot be normalised", exc_info=True)
            out = ""
        for i, n in enumerate(names):
            out = out.replace(f"<n_{chr(97 + i)}>", n)
        for i, p in enumerate(pinyin):
            out = out.replace(f"<pinyin_{chr(97 + i)}>", _pinyin(p))
        return _FIND_ZH.sub(lambda m: _MARKS_ZH[m.group()], out)

    def tokenize(self, text: str) -> list[str]:
        if not text:
            return []
        if len(text.strip()) != 1:
            text = self.normalize(text)
            text = " ".join(w.upper() for w in (w.strip() for w in _CJK.split(text.strip())) if w)
        return self.sp.Encode(text, out_type=str)

    def __call__(self, text: str) -> list[list[int]]:
        text = text.encode(errors="ignore").decode()  # without halves of emoji: upstream fails if a text was cut there
        with self.lock:
            have = self.recent.get(text)
            if have is None:
                unknown = self.sp.unk_id()
                have = [[self.ids.get(t, unknown) for t in s] for s in split(self.tokenize(text))]
                self.recent[text] = have
                if len(self.recent) > self.keep:
                    self.recent.popitem(last=False)
            else:
                self.recent.move_to_end(text)
            return [list(s) for s in have]
