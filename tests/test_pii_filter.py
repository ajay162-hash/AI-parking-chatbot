"""Tests for guardrails/pii_filter.py."""

from __future__ import annotations

import pytest

from parking_chatbot.guardrails.pii_filter import (
    RegexPIIFilter,
    filter_pii,
    get_pii_filter,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _clear_filter_cache():
    """Ensure lru_cache does not bleed between tests."""
    get_pii_filter.cache_clear()
    yield
    get_pii_filter.cache_clear()


@pytest.fixture()
def pf() -> RegexPIIFilter:
    return RegexPIIFilter()


# ---------------------------------------------------------------------------
# Email
# ---------------------------------------------------------------------------


def test_redacts_plain_email(pf):
    assert pf.filter("Contact us at support@parkingco.com today.") == (
        "Contact us at [EMAIL] today."
    )


def test_redacts_email_with_plus(pf):
    result = pf.filter("Email foo+bar@example.co.uk for help.")
    assert "[EMAIL]" in result
    assert "@" not in result


def test_multiple_emails_redacted(pf):
    text = "From: alice@a.com To: bob@b.org"
    result = pf.filter(text)
    assert result.count("[EMAIL]") == 2


# ---------------------------------------------------------------------------
# Phone numbers
# ---------------------------------------------------------------------------


def test_redacts_uk_mobile(pf):
    result = pf.filter("Call 07700 900123 to book.")
    assert "[PHONE]" in result
    assert "07700" not in result


def test_redacts_international_prefix(pf):
    result = pf.filter("Reach us at +44 7700 900456.")
    assert "[PHONE]" in result


def test_redacts_london_landline(pf):
    result = pf.filter("Office: 020 7946 0123")
    assert "[PHONE]" in result


# ---------------------------------------------------------------------------
# Vehicle registration plates
# ---------------------------------------------------------------------------


def test_redacts_uk_reg_plate(pf):
    result = pf.filter("My car is AB12 CDE, please book it.")
    assert "[REG_PLATE]" in result
    assert "AB12" not in result


def test_reg_plate_case_insensitive(pf):
    result = pf.filter("reg: ab12 cde")
    assert "[REG_PLATE]" in result


# ---------------------------------------------------------------------------
# National Insurance number
# ---------------------------------------------------------------------------


def test_redacts_ni_number(pf):
    result = pf.filter("NI: AB 12 34 56 C")
    assert "[NI_NUMBER]" in result
    assert "AB 12 34 56 C" not in result


# ---------------------------------------------------------------------------
# Credit card
# ---------------------------------------------------------------------------


def test_redacts_credit_card(pf):
    result = pf.filter("Pay with 4111 1111 1111 1111 please.")
    assert "[CARD]" in result
    assert "4111" not in result


# ---------------------------------------------------------------------------
# Clean text unchanged
# ---------------------------------------------------------------------------


def test_clean_text_unchanged(pf):
    text = "The parking lot opens at 06:00 on weekdays."
    assert pf.filter(text) == text


# ---------------------------------------------------------------------------
# Mixed PII
# ---------------------------------------------------------------------------


def test_mixed_pii_all_redacted(pf):
    text = (
        "Name: John Smith. Email: john@example.com. "
        "Phone: 07700 900999. Car: XY21 ABC."
    )
    result = pf.filter(text)
    assert "[EMAIL]" in result
    assert "[PHONE]" in result
    assert "[REG_PLATE]" in result
    assert "john@example.com" not in result
    assert "07700" not in result
    assert "XY21 ABC" not in result


# ---------------------------------------------------------------------------
# Type error
# ---------------------------------------------------------------------------


def test_non_string_raises(pf):
    with pytest.raises(TypeError):
        pf.filter(12345)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Factory / get_pii_filter
# ---------------------------------------------------------------------------


def test_get_pii_filter_regex_backend():
    f = get_pii_filter("regex")
    assert isinstance(f, RegexPIIFilter)


def test_get_pii_filter_unknown_raises():
    with pytest.raises(ValueError, match="Unknown pii_backend"):
        get_pii_filter("unknown_backend")


def test_get_pii_filter_caches_instance():
    f1 = get_pii_filter("regex")
    f2 = get_pii_filter("regex")
    assert f1 is f2


# ---------------------------------------------------------------------------
# Module-level convenience wrapper
# ---------------------------------------------------------------------------


def test_filter_pii_convenience_wrapper():
    result = filter_pii("Email me at hello@world.com", backend="regex")
    assert "[EMAIL]" in result
    assert "hello@world.com" not in result
