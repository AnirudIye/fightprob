"""Fighter-name normalisation for joining sources that spell names differently."""

import re
import unicodedata
from collections import Counter


def normalise_name(name: str) -> str:
    """Lower-case, strip accents and punctuation: "José Aldo Jr." -> "jose aldo jr"."""
    ascii_name = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    return re.sub(r"\s+", " ", re.sub(r"[^a-z ]", " ", ascii_name.lower())).strip()


def pair_key(name_one: str, name_two: str) -> str:
    """Order-independent key for a pair of fighters."""
    return "|".join(sorted((normalise_name(name_one), normalise_name(name_two))))


_SUFFIXES = {"jr", "sr", "ii", "iii"}


def last_name(name: str) -> str:
    """Family name without generational suffixes: "Khalil Rountree Jr." -> "rountree"."""
    tokens = [token for token in normalise_name(name).split() if token not in _SUFFIXES]
    return tokens[-1] if tokens else ""


def last_pair_key(name_one: str, name_two: str) -> str:
    """Order-independent key on family names, for sources that shorten or vary first names."""
    return "|".join(sorted((last_name(name_one), last_name(name_two))))


def char_dice(text_one: str, text_two: str) -> float:
    """Letter-multiset overlap in [0, 1], blind to word order and spacing.

    "Yadong Song" and "Song Yadong", or "Su Mudaerji" and "Sumudaerji", score 1.0.
    """
    one = Counter(normalise_name(text_one).replace(" ", ""))
    two = Counter(normalise_name(text_two).replace(" ", ""))
    total = sum(one.values()) + sum(two.values())
    return 2 * sum((one & two).values()) / total if total else 0.0
