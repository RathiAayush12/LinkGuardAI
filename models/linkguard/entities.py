"""Exact entity resolution, plus fuzzy identity comparison used only as supporting evidence."""
import unicodedata
from datetime import date
from difflib import SequenceMatcher
from functools import lru_cache

RELATIONS = {"device": "device_id", "sim": "sim_hash", "account": "payout_account_hash"}
# Placeholder values are not identifiers: linking on them would join strangers.
PLACEHOLDERS = {"", "na", "n/a", "null", "none", "nan", "unknown", "undefined", "0", "-"}


def canonical(value):
    """Canonical identifier, or None when the value identifies nothing."""
    v = value.strip().casefold()
    return None if v in PLACEHOLDERS or not v.strip("0-:") else v


def norm_name(name):
    text = unicodedata.normalize("NFKC", name).casefold()
    return " ".join("".join(c if c.isalnum() or unicodedata.category(c)[0] == "M" else " "
                            for c in text).split())


@lru_cache(maxsize=200_000)
def name_similarity(a, b):
    """0..1 similarity of two normalised names; tolerant of typos, initials and word order."""
    if a == b:
        return 1.0
    ta, tb = sorted(a.split()), sorted(b.split())
    if not ta or not tb:
        return 0.0
    best = SequenceMatcher(None, " ".join(ta), " ".join(tb), autojunk=False).ratio()
    if len(ta) == len(tb):
        total = 0.0
        for x, y in zip(a.split(), b.split()):
            if min(len(x), len(y)) == 1:
                total += 0.85 if x[0] == y[0] else 0.0
            else:
                total += SequenceMatcher(None, x, y, autojunk=False).ratio()
        best = max(best, total / len(ta))
    return best


def parse_dob(text):
    try:
        return date.fromisoformat(text[:10]).toordinal()
    except ValueError:
        return None


class Entities:
    """Entity -> application lookup tables for a whole file."""

    def __init__(self, rows):
        self.keys = {r: [canonical(row[c]) for row in rows] for r, c in RELATIONS.items()}
        self.members = {r: {} for r in RELATIONS}
        for r, keys in self.keys.items():
            for i, k in enumerate(keys):
                if k is not None:
                    self.members[r].setdefault(k, []).append(i)

    def shared(self, idx, relation):
        """{entity: [applications]} for entities used by two or more of the given applications."""
        out = {}
        for i in idx:
            k = self.keys[relation][i]
            if k is not None:
                out.setdefault(k, []).append(i)
        return {k: v for k, v in out.items() if len(v) > 1}
