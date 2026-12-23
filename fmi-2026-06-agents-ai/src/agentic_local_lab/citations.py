"""Deterministic citation ID validation for retrieved evidence."""
import re

_CITATION_PATTERN = re.compile(r"\[([a-z0-9-]+)\]")

def unsupported_citation_ids(answer: str, allowed_ids: set[str]) -> set[str]:
    """Return cited document IDs that were not retrieved for this run."""
    return set(_CITATION_PATTERN.findall(answer)) - set(allowed_ids)
