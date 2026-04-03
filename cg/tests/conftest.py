"""Pytest configuration for Contract Guardian tests."""

import pytest


def pytest_configure(config: pytest.Config) -> None:
    """Configure pytest markers."""
    config.addinivalue_line(
        "markers",
        "integration: marks tests as integration tests (require real models)",
    )


@pytest.fixture
def sample_text_de() -> str:
    """Sample German contract text."""
    return """Die Kündigungsfrist beträgt 6 Wochen zum Monatsende.
Der Mieter ist verpflichtet, die Miete pünktlich zu zahlen.
Bei Zahlungsverzug können Mahngebühren erhoben werden.
"""


@pytest.fixture
def sample_text_de_modified() -> str:
    """Modified version of sample German contract text."""
    return """Die Kündigungsfrist beträgt 4 Wochen zum Monatsende.
Der Mieter ist nicht verpflichtet, die Miete pünktlich zu zahlen.
Bei Zahlungsverzug werden Mahngebühren erhoben.
"""
