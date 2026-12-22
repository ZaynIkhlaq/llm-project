"""Urdu text normalisation. Written for this assignment; no Urdu NLP library.

normalize(text) is applied to the corpus BEFORE tokenizer training. The tokenizer
itself never normalises (it must be lossless).

Decisions:
  * NFC first, so base letter + hamza-above (U+0654) joins into one code point
    (e.g. ہ + U+0654 -> ۂ U+06C2), as most Urdu keyboards type it.
  * Arabic look-alike letters map to the Urdu letter (yeh, alef maksura, kaf, heh).
    Gol heh U+06C1 and do-chashmi heh U+06BE stay separate letters.
  * Tatweel and invisible/direction characters are removed.
  * ZWNJ (U+200C) is removed. Urdu text types it inconsistently (the same word
    appears with and without it), so keeping it would split one word into two
    token sequences and would cut words in the pre-tokeniser. The cost is a few
    words that lose a visual gap; we accept that.
  * Digits: Arabic-Indic and Extended Arabic-Indic digits become ASCII 0-9.
  * Diacritics (zabar, zer, pesh, shadda...) are KEPT: they carry meaning and
    part C of the report studies them.
"""
import re
import unicodedata

_MAP = {
    "ي": "ی",  # Arabic yeh -> Urdu yeh
    "ى": "ی",  # alef maksura -> Urdu yeh
    "ك": "ک",  # Arabic kaf -> Urdu kaf
    "ه": "ہ",  # Arabic heh -> gol heh
    " ": " ", " ": " ", " ": " ", " ": " ", " ": " ",
    " ": " ", "　": " ", " ": "\n", " ": "\n", "\r": "\n",
    "٫": ".", "٬": ",",  # Arabic decimal / thousands separators
}
for i in range(10):
    _MAP[chr(0x0660 + i)] = str(i)
    _MAP[chr(0x06F0 + i)] = str(i)

_REMOVE = (
    "ـ"                      # tatweel
    "​‌‍"          # zero width space, ZWNJ, ZWJ
    "‎‏"                # LRM, RLM
    "‪‫‬‭‮"  # bidi embeddings
    "⁠⁦⁧⁨⁩"  # word joiner, isolates
    "﻿­؜"          # BOM, soft hyphen, Arabic letter mark
)
for c in _REMOVE:
    _MAP[c] = None
# other control characters except newline and tab
for cp in list(range(0, 32)) + list(range(0x7F, 0xA0)):
    if chr(cp) not in "\n\t":
        _MAP[chr(cp)] = None

_TABLE = {ord(k): v for k, v in _MAP.items()}
_SPACES = re.compile(r"[ \t]+")
_BLANKS = re.compile(r" ?\n ?")
_NEWLINES = re.compile(r"\n{3,}")


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFC", text)
    text = text.translate(_TABLE)
    text = unicodedata.normalize("NFC", text)  # mapping can create new compositions
    text = _SPACES.sub(" ", text)
    text = _BLANKS.sub("\n", text)
    text = _NEWLINES.sub("\n\n", text)
    return text.strip()


if __name__ == "__main__":
    tests = ["كتاب", "ي ى ك ه", "٠١٢ ۰۱۲", "اردو‌زبان", "ۂ", "a  b", "ـــ"]
    for t in tests:
        print(repr(t), "->", repr(normalize(t)))
