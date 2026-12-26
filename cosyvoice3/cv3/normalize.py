"""Applies the grammars for text normalisation: "3.5%" -> "百分之三点五".

    python -P normalize.py GRAMMARS

Every line on stdin is a JSON list of a language ("zh" or "en") and a text; every line on stdout is the result, a JSON
string.  The end of the input ends the program.

This is a program of its own because the library that searches the grammars never releases the interpreter lock: 0.1 to
0.2 ms per character, in which the thread that feeds the GPU could do nothing for anybody.  text.py starts it.
"""
# The order of the fields and the parser follow wetext/token_parser.py, Copyright (c) 2022 Zhendong Peng, under the
# Apache License 2.0.  See NOTICE.

from __future__ import annotations

import json
import re
import signal
import sys
from pathlib import Path

from kaldifst import TextNormalizer

_TOKEN = re.compile(r"\s*([A-Za-z_]+) \{")
_FIELD = re.compile(r'\s*([A-Za-z_]+): "((?:\\.|[^"\\])*)"', re.DOTALL)
# Field order in which the verbaliser grammars expect the tagger's output.
_ORDER = {
    "zh": {
        "date": ("year", "month", "day"),
        "fraction": ("denominator", "numerator"),
        "measure": ("denominator", "numerator", "value"),
        "money": ("value", "currency"),
        "time": ("noon", "hour", "minute", "second"),
    },
    "en": {
        "date": ("preserve_order", "text", "day", "month", "year"),
        "money": ("integer_part", "fractional_part", "quantity", "currency_maj"),
    },
}


class Normalizer:
    """wetext's normalisation of a text with digits: tag, reorder the fields of each token, verbalise."""

    def __init__(self, directory: Path, lang: str):
        self.tag, self.verbalize = (
            TextNormalizer(str(directory / lang / "tn" / f"{n}.fst")) for n in ("tagger", "verbalizer")
        )
        self.order = _ORDER[lang]

    def __call__(self, text: str) -> str:
        tagged = self.tag(text)  # empty if the text has symbols the grammar does not know
        return (tagged and self.verbalize(self._reorder(tagged))) or text

    def _reorder(self, tagged: str) -> str:
        out, i = [], 0
        while (m := _TOKEN.match(tagged, i)) is not None:
            name, i, fields = m.group(1), m.end(), []
            while (f := _FIELD.match(tagged, i)) is not None:
                fields.append(f.groups())
                i = f.end()
            i = tagged.index("}", i) + 1
            keys, members = [k for k, _ in fields], dict(fields)
            if name in self.order and members.get("preserve_order") != "true":
                keys = [k for k in self.order[name] if k in members]
            out.append(name + " {" + "".join(f' {k}: "{members[k]}"' for k in keys) + " }")
        return " ".join(out)


def main() -> None:
    signal.signal(signal.SIGINT, signal.SIG_IGN)  # Ctrl-C reaches this process as well; the engine decides when to end
    normalizers = {lang: Normalizer(Path(sys.argv[1]), lang) for lang in _ORDER}
    for line in sys.stdin.buffer:
        lang, text = json.loads(line)
        sys.stdout.buffer.write(json.dumps(normalizers[lang](text)).encode() + b"\n")
        sys.stdout.buffer.flush()


if __name__ == "__main__":
    main()
