"""STT quality: Unicode-aware normalisation, Levenshtein alignment, WER and CER.

Works for Indic scripts (Devanagari, Telugu, ...): normalisation keeps combining
vowel signs / viramas (Unicode categories Mn/Mc) and only removes punctuation,
symbols and format characters such as ZWJ/ZWNJ.
"""

from __future__ import annotations

import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass

from .models import Call


def normalize(text: str, *, lowercase: bool = True) -> str:
    text = unicodedata.normalize("NFKC", text)
    if lowercase:
        text = text.casefold()
    out = []
    for ch in text:
        cat = unicodedata.category(ch)
        if ch in "'\u2019":  # drop apostrophes so "it's" == "its"
            continue
        if cat[0] in "PS":  # punctuation (incl. Devanagari danda) and symbols
            out.append(" ")
        elif cat == "Cf":  # zero-width joiners etc.
            continue
        else:
            out.append(ch)
    return " ".join("".join(out).split())


def graphemes(text: str) -> list[str]:
    """Approximate grapheme clusters: attach combining marks (M*) to the preceding base."""
    clusters: list[str] = []
    for ch in text:
        if clusters and unicodedata.category(ch)[0] == "M":
            clusters[-1] += ch
        else:
            clusters.append(ch)
    return clusters


@dataclass(frozen=True)
class EditCounts:
    substitutions: int = 0
    deletions: int = 0
    insertions: int = 0
    hits: int = 0

    @property
    def errors(self) -> int:
        return self.substitutions + self.deletions + self.insertions

    @property
    def ref_len(self) -> int:
        return self.substitutions + self.deletions + self.hits

    def __add__(self, other: EditCounts) -> EditCounts:
        return EditCounts(
            self.substitutions + other.substitutions,
            self.deletions + other.deletions,
            self.insertions + other.insertions,
            self.hits + other.hits,
        )

    @property
    def rate(self) -> float | None:
        if self.ref_len == 0:
            return None if self.insertions == 0 else 1.0
        return self.errors / self.ref_len


def align(ref: Sequence[str], hyp: Sequence[str]) -> EditCounts:
    """Minimum-edit-distance alignment (unit costs) returning S/D/I/hit counts."""
    # Each cell: (cost, subs, dels, ins, hits); ties prefer fewer cost then substitutions.
    prev = [(j, 0, 0, j, 0) for j in range(len(hyp) + 1)]
    for i in range(1, len(ref) + 1):
        cur = [(i, 0, i, 0, 0)]
        for j in range(1, len(hyp) + 1):
            c, s, d, n, h = prev[j - 1]
            hit = ref[i - 1] == hyp[j - 1]
            diag = (c, s, d, n, h + 1) if hit else (c + 1, s + 1, d, n, h)
            c, s, d, n, h = prev[j]
            up = (c + 1, s, d + 1, n, h)
            c, s, d, n, h = cur[j - 1]
            left = (c + 1, s, d, n + 1, h)
            cur.append(min(diag, up, left, key=lambda x: x[0]))
        prev = cur
    _, s, d, n, h = prev[-1]
    return EditCounts(s, d, n, h)


def word_counts(ref: str, hyp: str) -> EditCounts:
    return align(normalize(ref).split(), normalize(hyp).split())


def char_counts(ref: str, hyp: str, *, unit: str = "char") -> EditCounts:
    split = graphemes if unit == "grapheme" else list
    r, h = normalize(ref).replace(" ", ""), normalize(hyp).replace(" ", "")
    return align(split(r), split(h))


def wer(ref: str, hyp: str) -> float | None:
    return word_counts(ref, hyp).rate


def cer(ref: str, hyp: str, *, unit: str = "char") -> float | None:
    return char_counts(ref, hyp, unit=unit).rate


def stt_quality(call: Call) -> dict:
    """Corpus-level WER/CER over the user turns of a call that carry a ``reference``."""
    w, c, g, n = EditCounts(), EditCounts(), EditCounts(), 0
    for t in call.turns:
        if t.speaker == "user" and t.reference is not None:
            w += word_counts(t.reference, t.text)
            c += char_counts(t.reference, t.text)
            g += char_counts(t.reference, t.text, unit="grapheme")
            n += 1
    return {"turns": n, "word": w, "char": c, "grapheme": g}


def rate_dict(counts: EditCounts) -> dict:
    rate = counts.rate
    return {
        "rate": None if rate is None else round(rate, 4),
        "errors": counts.errors,
        "ref_len": counts.ref_len,
        "S": counts.substitutions,
        "D": counts.deletions,
        "I": counts.insertions,
    }
