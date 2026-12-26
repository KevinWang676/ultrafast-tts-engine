"""Text frontend: normalisation, sentence splitting and tokenisation.

Produces exactly what CosyVoiceFrontEnd does with its default (wetext) normaliser -- tests/test_text.py checks both
against each other -- but needs neither ModelScope nor transformers at run time, and turns the inputs on which upstream
raises an IndexError (nothing speakable left, trailing blank) into defined behaviour.
"""
# The rules follow cosyvoice/utils/frontend_utils.py and cosyvoice/cli/frontend.py, Copyright (c) 2024 Alibaba Inc
# (authors: Xiang Lyu, Zhihao Du), under the Apache License 2.0.  See NOTICE.

from __future__ import annotations

import json
import queue
import re
import select
import subprocess
import sys
import threading
from itertools import groupby
from pathlib import Path

import inflect
import regex
from tokenizers import AddedToken, Regex, Tokenizer, decoders, models, normalizers, pre_tokenizers

END_OF_PROMPT = "<|endofprompt|>"
_CHINESE = re.compile(r"[\u4e00-\u9fff]")
_ONLY_PUNCTUATION = regex.compile(r"[\p{P}\p{S}]*")
_QWEN_SPLIT = r"""(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"""  # noqa: E501

MAX_LEN, MIN_LEN, MERGE_LEN = 80, 60, 20  # segment limits: characters for Chinese, tokens otherwise
HARD_LIMIT = 200  # tokens in one piece: 45 to 60 s of speech, the model was trained on 30 s


class _Normalizers:
    """The program normalize.py, running twice, so that a long text does not keep the others waiting.  If one of the
    processes ends or hangs, another one takes its place."""

    PROCESSES, SECONDS = 2, 30  # time limit; 5000 characters take one second

    def __init__(self, grammars: Path):
        self._command = [sys.executable, "-P", str(Path(__file__).with_name("normalize.py")), str(grammars)]
        self._idle: queue.LifoQueue[subprocess.Popen] = queue.LifoQueue()
        for _ in range(self.PROCESSES):
            self._idle.put(self._start())

    def _start(self) -> subprocess.Popen:
        return subprocess.Popen(self._command, stdin=subprocess.PIPE, stdout=subprocess.PIPE)

    def __call__(self, lang: str, text: str) -> str:
        if not re.search(r"\d", text):
            return text
        process = self._idle.get()
        try:
            for _ in range(2):  # the first process may have ended long ago
                if (result := self._result(process, lang, text)) is not None:
                    return result
                process.kill()
                process.communicate()
                process = self._start()
        finally:
            self._idle.put(process)
        raise RuntimeError("text normalisation failed twice; its process may have left a message in the log")

    def _result(self, process: subprocess.Popen, lang: str, text: str) -> str | None:
        """None if the process ends, or gives no answer in time."""
        if process.poll() is not None:
            return None
        try:
            process.stdin.write(json.dumps([lang, text]).encode() + b"\n")
            process.stdin.flush()
        except BrokenPipeError:
            return None
        ready = select.poll()
        ready.register(process.stdout, select.POLLIN)
        answer = process.stdout.readline() if ready.poll(1000 * self.SECONDS) else b""
        return json.loads(answer) if answer.endswith(b"\n") else None

    def close(self) -> None:
        """Ends the processes once they are idle.  Another text would start one again."""
        processes = [self._idle.get() for _ in range(self.PROCESSES)]
        for process in processes:
            process.communicate()  # closes its input
            self._idle.put(process)


def build_tokenizer(directory: Path) -> Tokenizer:
    """Qwen2 byte-level BPE plus CosyVoice3's special tokens, in upstream's registration order (their ids matter)."""
    tok = Tokenizer(models.BPE.from_file(str(directory / "vocab.json"), str(directory / "merges.txt")))
    tok.normalizer = normalizers.NFC()
    tok.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(Regex(_QWEN_SPLIT), "isolated"),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ]
    )
    tok.decoder = decoders.ByteLevel()
    special = ["<|endoftext|>", *Path(__file__).with_name("special_tokens.txt").read_text("utf-8").split("\n")[:-1]]
    tok.add_special_tokens([AddedToken(t, normalized=False, special=True) for t in special])
    if tok.token_to_id(END_OF_PROMPT) != 151646:
        raise RuntimeError("unexpected vocabulary: <|endofprompt|> must have id 151646")
    return tok


class TextFrontend:
    def __init__(self, tokenizer_dir: str | Path, grammar_dir: str | Path):
        self.tokenizer = build_tokenizer(Path(tokenizer_dir))
        self._normalize = _Normalizers(Path(grammar_dir))
        self._inflect = inflect.engine()
        self._lock = threading.Lock()  # for inflect, which keeps the number it is working on in its attributes

    def close(self) -> None:
        self._normalize.close()

    def encode(self, text: str) -> list[int]:
        return self.tokenizer.encode(text).ids

    # ---- normalisation ---------------------------------------------------------------------------
    def segments(self, text: str, limit: int = HARD_LIMIT, literal: bool = False) -> list[str]:
        """Normalised text split into the pieces that are synthesised one by one; empty if there is nothing to say.
        Text with control tokens is taken literally, and with `literal` any text.

        The pieces are upstream's as long as they have at most `limit` tokens.  Upstream has no limit, but its pieces
        are only that long without sentence marks, or if the limit is low because of slow speech; see `_cut`."""
        if literal or ("<|" in text and "|>" in text):
            return (
                [text]
                if len(self.encode(text)) <= limit
                else self._cut(self._split(text, _CHINESE.search(text) is not None), limit)
            )
        text = text.strip()
        if not text:
            return []
        zh = _CHINESE.search(text) is not None
        text = self._normalize("zh" if zh else "en", text)
        if zh:
            text = _drop_blanks(text.replace("\n", ""))
            text = text.replace("²", "平方").replace("³", "立方").replace(".", "。").replace(" - ", "，")
            text = text.translate(_BRACKETS).replace("——", " ")
            text = re.sub(r"[，,、]+$", "。", text)
        else:
            text = "".join(
                self._words("".join(g)) if digits else "".join(g) for digits, g in groupby(text, str.isdigit)
            )
        return self._cut([s for s in self._split(text, zh) if not _ONLY_PUNCTUATION.fullmatch(s)], limit)

    def _cut(self, pieces: list[str], limit: int) -> list[str]:
        """Divides pieces of more than `limit` tokens, preferably at a comma or blank in the second half."""
        out = []
        for s in pieces:
            parts = []
            while len(spans := self.tokenizer.encode(s).offsets) > limit:
                stop = max(spans[limit][0], 1)  # characters covered by the first `limit` tokens
                at = max(s.rfind(c, stop // 2, stop) for c in "，,\n ") + 1 or stop
                parts.append(s[:at])
                s = s[at:]
            parts.append(s)
            # Of parts without any words only what may end the sentence is kept.
            while len(parts) > 1 and _ONLY_PUNCTUATION.fullmatch(marks := "".join(parts[-1].split())):
                parts.pop()
                parts[-1] += marks[:2]
            out += parts
        return out

    def _words(self, digits: str) -> str:
        try:
            with self._lock:
                return self._inflect.number_to_words(digits)
        except Exception:  # out of inflect's range: read the digits as they are
            return digits

    def _split(self, text: str, zh: bool) -> list[str]:
        if not text:
            return []
        marks = "。？！；：、.?!;" if zh else ".?!;:"
        if text[-1] not in marks:
            text += "。" if zh else "."
        size = len if zh else lambda s: len(self.encode(s))
        pieces, start = [], 0
        for i, c in enumerate(text):
            if c not in marks:
                continue
            if i > start:
                pieces.append(text[start : i + 1])
            start = i + 1
            if text[i + 1 : i + 2] in ('"', "”"):  # a closing quote belongs to the sentence before it
                if pieces:
                    pieces[-1] += text[i + 1]
                start = i + 2
        out, cur = [], ""
        for p in pieces:
            if size(cur + p) > MAX_LEN and size(cur) > MIN_LEN:
                out.append(cur)
                cur = ""
            cur += p
        if cur:
            if out and size(cur) < MERGE_LEN:
                out[-1] += cur
            else:
                out.append(cur)
        return out


_BRACKETS = str.maketrans("", "", "（）【】`")


def _drop_blanks(text: str) -> str:
    """Remove blanks unless they separate two ASCII characters."""

    def keep(c):
        return c.isascii() and c not in ("", " ")

    return "".join(
        c
        for i, c in enumerate(text)
        if c != " " or (keep(text[i + 1 : i + 2]) and keep(text[i - 1 : i] if i else text[-1]))
    )
