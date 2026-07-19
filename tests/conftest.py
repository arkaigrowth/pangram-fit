"""Shared pytest fixtures. Loads the real captured Pangram /v3 responses so the
parser and CLI are tested against ground truth, never against guessed shapes."""
import json
import pathlib

import pytest

FIXTURES = pathlib.Path(__file__).parent / "fixtures"


@pytest.fixture
def fixtures_dir() -> pathlib.Path:
    return FIXTURES


@pytest.fixture
def load_fixture():
    """Return a loader: ``load_fixture("ai_slop")`` -> parsed probe_ai_slop.json."""

    def _load(name: str) -> dict:
        fname = name if name.endswith(".json") else f"probe_{name}.json"
        return json.loads((FIXTURES / fname).read_text())

    return _load


@pytest.fixture(params=sorted(p.name for p in FIXTURES.glob("probe_*.json")))
def any_fixture(request) -> dict:
    """Parametrized over every captured fixture, for round-trip parser tests."""
    return json.loads((FIXTURES / request.param).read_text())
