"""Fighter-name normalisation for joining sources that spell names differently."""

import re
import unicodedata


def normalise_name(name: str) -> str:
    """Lower-case, strip accents and punctuation: "José Aldo Jr." -> "jose aldo jr"."""
    ascii_name = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    return re.sub(r"\s+", " ", re.sub(r"[^a-z ]", " ", ascii_name.lower())).strip()


def pair_key(name_one: str, name_two: str) -> str:
    """Order-independent key for a pair of fighters."""
    return "|".join(sorted((normalise_name(name_one), normalise_name(name_two))))
