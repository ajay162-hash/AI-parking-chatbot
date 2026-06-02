"""PII filter with swappable backends.

Provides a clean :func:`filter_pii` function that redacts personally
identifiable information from any text string.  Two backends are supported:

* ``"regex"`` — zero additional dependencies; covers the most common PII
  patterns (email, phone, UK/international, credit cards, NI numbers, etc.).
  Safe for CI and unit tests.
* ``"presidio"`` — Microsoft Presidio + spaCy NER for higher-recall detection.
  Requires ``presidio-analyzer``, ``presidio-anonymizer``, and the spaCy model
  ``en_core_web_lg`` (~560 MB).  Select via ``pii_backend="presidio"`` in
  ``.env`` or config.

Usage::

    from parking_chatbot.guardrails.pii_filter import get_pii_filter

    pf = get_pii_filter()
    clean = pf.filter("Call me on 07700 900123 or email me at foo@bar.com")
    # → "Call me on [PHONE] or email me at [EMAIL]"
"""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from functools import lru_cache

# ---------------------------------------------------------------------------
# Abstract base
# ---------------------------------------------------------------------------


class PIIFilter(ABC):
    """Minimal interface every backend must implement."""

    @abstractmethod
    def filter(self, text: str) -> str:
        """Return *text* with all detectable PII replaced by placeholder tokens."""


# ---------------------------------------------------------------------------
# Regex patterns
# ---------------------------------------------------------------------------

# Each tuple: (compiled pattern, replacement token)
_REGEX_RULES: list[tuple[re.Pattern[str], str]] = [
    # Email addresses
    (
        re.compile(
            r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b",
            re.IGNORECASE,
        ),
        "[EMAIL]",
    ),
    # Credit / debit card numbers (13-19 digits, optionally grouped by spaces/dashes)
    (
        re.compile(r"\b(?:\d[ \-]?){13,19}\b"),
        "[CARD]",
    ),
    # UK National Insurance numbers  e.g. AB 12 34 56 C
    (
        re.compile(
            r"\b[A-CEGHJ-PR-TW-Z]{2}\s?\d{2}\s?\d{2}\s?\d{2}\s?[A-D]\b",
            re.IGNORECASE,
        ),
        "[NI_NUMBER]",
    ),
    # UK mobile/landline — various formats:
    #   07700 900123 | +44 7700 900123 | 020 7946 0123 | (020) 7946 0123
    (
        re.compile(
            r"""
            (?:
              (?:\+44|0044)[\s\-]?(?:\d[\s\-]?){9,10}  # international +44/0044
              |
              0\d{4}[\s\-]?\d{6}                        # mobile 07xxx xxxxxx
              |
              0\d{3}[\s\-]?\d{3}[\s\-]?\d{4}           # landline 0xxx xxx xxxx
              |
              0\d{2}[\s\-]?\d{4}[\s\-]?\d{4}           # London 0xx xxxx xxxx
              |
              \(\d{2,5}\)[\s\-]?\d{3,4}[\s\-]?\d{4}   # (STD) subscriber
            )
            """,
            re.VERBOSE,
        ),
        "[PHONE]",
    ),
    # Generic international phone number (starts with + and has 7-15 digits)
    (
        re.compile(r"\+\d[\d\s\-\(\)]{6,17}\d"),
        "[PHONE]",
    ),
    # Vehicle registration plates — UK format (e.g. AB12 CDE)
    (
        re.compile(
            r"\b[A-Z]{2}\d{2}\s?[A-Z]{3}\b",
            re.IGNORECASE,
        ),
        "[REG_PLATE]",
    ),
]


class RegexPIIFilter(PIIFilter):
    """Fast, dependency-free PII redaction using regex rules."""

    def filter(self, text: str) -> str:
        if not isinstance(text, str):
            raise TypeError(f"text must be str, got {type(text).__name__!r}")
        for pattern, token in _REGEX_RULES:
            text = pattern.sub(token, text)
        return text


# ---------------------------------------------------------------------------
# Presidio backend (optional / lazy-loaded)
# ---------------------------------------------------------------------------


class PresidioPIIFilter(PIIFilter):
    """Presidio-backed PII filter.

    Requires ``presidio-analyzer``, ``presidio-anonymizer``, and the spaCy
    model ``en_core_web_lg``.  Both are loaded lazily on the first call so
    import overhead is zero when the backend is not active.
    """

    def __init__(self) -> None:
        self._analyzer = None
        self._anonymizer = None

    def _load(self) -> None:
        if self._analyzer is not None:
            return
        try:
            from presidio_analyzer import AnalyzerEngine  # type: ignore[import]
            from presidio_anonymizer import AnonymizerEngine  # type: ignore[import]
        except ImportError as exc:
            raise ImportError(
                "presidio-analyzer and presidio-anonymizer are required for "
                "pii_backend='presidio'.  Install with: "
                "pip install presidio-analyzer presidio-anonymizer && "
                "python -m spacy download en_core_web_lg"
            ) from exc
        self._analyzer = AnalyzerEngine()
        self._anonymizer = AnonymizerEngine()

    def filter(self, text: str) -> str:
        if not isinstance(text, str):
            raise TypeError(f"text must be str, got {type(text).__name__!r}")
        self._load()
        results = self._analyzer.analyze(text=text, language="en")  # type: ignore[union-attr]
        anonymized = self._anonymizer.anonymize(text=text, analyzer_results=results)  # type: ignore[union-attr]
        return anonymized.text


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------


@lru_cache(maxsize=1)
def get_pii_filter(backend: str | None = None) -> PIIFilter:
    """Return a cached :class:`PIIFilter` for the requested backend.

    Parameters
    ----------
    backend:
        ``"regex"`` (default) or ``"presidio"``.  When *None*, the value is
        read from :func:`~parking_chatbot.config.get_settings`.
    """
    if backend is None:
        from parking_chatbot.config import get_settings

        backend = get_settings().pii_backend

    backend = backend.lower().strip()
    if backend == "presidio":
        return PresidioPIIFilter()
    if backend == "regex":
        return RegexPIIFilter()
    raise ValueError(
        f"Unknown pii_backend {backend!r}. Choose 'regex' or 'presidio'."
    )


# ---------------------------------------------------------------------------
# Module-level convenience wrapper
# ---------------------------------------------------------------------------


def filter_pii(text: str, *, backend: str | None = None) -> str:
    """Redact PII from *text* using the configured backend.

    This is a convenience wrapper around :func:`get_pii_filter` so callers
    don't need to hold a reference to the filter object::

        from parking_chatbot.guardrails.pii_filter import filter_pii
        safe = filter_pii("My email is user@example.com")
    """
    return get_pii_filter(backend).filter(text)
