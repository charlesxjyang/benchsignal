"""Check that a mention's evidence really occurs in the paper text, and where.

PDF text has hyphenated line breaks and ragged whitespace that models silently repair, so both sides are
normalized first. An exact match scores 100; otherwise a fuzzy partial match of 90+ still counts. The
position is reused when scoring, to pair up mentions from different models that quote the same passage.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Optional

from rapidfuzz import fuzz

VERIFIED_SCORE = 90.0
_DASHES = dict.fromkeys(map(ord, "‐‑‒–—―−"), "-")
_QUOTES = {ord(c): "'" for c in "‘’‚′"} | {ord(c): '"' for c in "“”„″"}


@dataclass(frozen=True)
class EvidenceMatch:
    verified: bool
    score: float
    start: Optional[int] = None  # offsets into the normalized source text
    end: Optional[int] = None


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).replace("­", "")
    text = text.translate(_DASHES).translate(_QUOTES)
    text = re.sub(r"(\w)-\s*\n\s*(\w)", r"\1\2", text)  # re-\ncorded -> recorded
    return re.sub(r"\s+", " ", text).casefold().strip()


class EvidenceLocator:
    """Normalizes one paper's text once, then locates any number of evidence strings in it."""

    def __init__(self, source: str):
        self.text = normalize(source)

    def locate(self, evidence: Optional[str]) -> EvidenceMatch:
        needle = normalize(evidence or "")
        if not needle:
            return EvidenceMatch(False, 0.0)
        start = self.text.find(needle)
        if start >= 0:
            return EvidenceMatch(True, 100.0, start, start + len(needle))
        alignment = fuzz.partial_ratio_alignment(needle, self.text, score_cutoff=VERIFIED_SCORE - 20)
        if alignment is None:
            return EvidenceMatch(False, 0.0)
        verified = alignment.score >= VERIFIED_SCORE
        return EvidenceMatch(verified, alignment.score, alignment.dest_start, alignment.dest_end)


def locate_evidence(evidence: Optional[str], source: str) -> EvidenceMatch:
    return EvidenceLocator(source).locate(evidence)
