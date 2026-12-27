import pytest

from urdu_normalize import normalize


@pytest.mark.parametrize("raw, expected", [
    ("\u0643\u062a\u0627\u0628", "\u06a9\u062a\u0627\u0628"),   # Arabic kaf -> Urdu kaf
    ("\u064a \u0649", "\u06cc \u06cc"),                           # Arabic yeh, alef maksura -> Urdu yeh
    ("\u0647", "\u06c1"),                                          # Arabic heh -> gol heh
    ("\u06be", "\u06be"),                                          # do-chashmi heh stays separate
    ("\u06c1\u0654", "\u06c2"),                                    # heh + hamza above joins (NFC)
    ("\u0660\u0661\u0662 \u06f3\u06f4", "012 34"),                 # both Arabic digit sets -> ASCII
    ("\u0627\u0631\u062f\u0648\u200c\u0632", "\u0627\u0631\u062f\u0648\u0632"),  # ZWNJ removed
    ("\u0640\u0640", ""),                                          # tatweel removed
    ("\u0628\u064e", "\u0628\u064e"),                              # diacritics kept
    ("a  b\t c", "a b c"),
    ("a \n\n\n\n b", "a\n\nb"),
])
def test_normalize(raw, expected):
    assert normalize(raw) == expected


def test_normalize_twice_changes_nothing():
    once = normalize("\u0643\u062a\u0627\u0628  \u0661\u0662\n\n\n\u064a")
    assert normalize(once) == once
