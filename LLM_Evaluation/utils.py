"""Shared utilities for answer parsing."""

import re

_YES_WORDS = {"yes", "yeah", "yep", "haan", "han", "ji", "bilkul", "ہاں", "جی", "بالکل", "جی ہاں"}
_NO_WORDS  = {"no", "nope", "nahi", "nahin", "نہیں", "جی نہیں", "نہ", "لا"}


def parse_yes_no(raw: str) -> str:
    """Extract Yes/No from raw model output. Returns 'Yes', 'No', or 'UNKNOWN'."""
    raw = re.sub(r'<think>.*?</think>', '', raw, flags=re.DOTALL)
    text = raw.strip()
    if not text:
        return "UNKNOWN"

    first = text.split()[0].rstrip(".,!?؟")
    if first.lower() in _YES_WORDS or first in _YES_WORDS:
        return "Yes"
    if first.lower() in _NO_WORDS or first in _NO_WORDS:
        return "No"

    # Whole-word English fallback
    lower = text.lower()
    if re.search(r"\byes\b", lower):
        return "Yes"
    if re.search(r"\bno\b", lower):
        return "No"

    # Urdu script substring fallback
    if "ہاں" in text or "جی ہاں" in text or "بالکل" in text:
        return "Yes"
    if "نہیں" in text or "جی نہیں" in text:
        return "No"

    return "UNKNOWN"
