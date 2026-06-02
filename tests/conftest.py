"""Shared pytest fixtures for the parking chatbot test suite.

Usage
-----
Add ``clear_settings_cache`` as a parameter to any test that overrides
environment variables and needs a fresh :class:`~parking_chatbot.config.Settings`
instance::

    def test_something(monkeypatch, clear_settings_cache):
        monkeypatch.setenv("GROQ_MODEL", "mixtral-8x7b-32768")
        settings = Settings()
        assert settings.groq_model == "mixtral-8x7b-32768"
"""

from __future__ import annotations

import pytest

from parking_chatbot.config import get_settings


@pytest.fixture()
def clear_settings_cache():
    """Clear the Settings LRU cache before *and* after each test.

    Ensures tests that mutate env-vars with ``monkeypatch`` get a fresh
    :class:`~parking_chatbot.config.Settings` instance rather than the
    previously cached singleton.
    """
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()
