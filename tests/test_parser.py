from __future__ import annotations

"""Offline tests for the tolerant Pangram /v3 parser + client.

Every test runs without network: the parser works on captured fixtures
(``tests/fixtures/probe_*.json``) and the client's only network seam
(``PangramClient._post_json``) is monkeypatched.
"""

import copy
import urllib.error

import pytest

from pangram_fit._envelope import AuthError, SchemaError, TransportError
from pangram_fit.pangram_client import (
    PangramClient,
    PangramResult,
    Window,
    parse_response,
)

# Names of the five captured fixtures and their verified verdicts (SCHEMA.md).
AI_FIXTURES = ("ai_slop", "short_ai", "human_idiosyncratic", "human_longform")
HUMAN_FIXTURES = ("casual_text",)


# --- round-trip parsing over every captured fixture -------------------------

def test_parse_every_fixture_populates_required_fields(any_fixture):
    """All 5 real fixtures parse and yield populated required fields."""
    result = parse_response(any_fixture)

    assert isinstance(result, PangramResult)
    # prediction_short is a non-empty verdict string.
    assert isinstance(result.prediction_short, str)
    assert result.prediction_short.strip() != ""
    assert result.prediction_short in ("AI", "Human")
    # fraction_ai is a float in the documented 0..1 range.
    assert isinstance(result.fraction_ai, float)
    assert 0.0 <= result.fraction_ai <= 1.0
    # windows is populated (every captured probe has exactly one coarse window).
    assert isinstance(result.windows, list)
    assert len(result.windows) >= 1
    assert all(isinstance(w, Window) for w in result.windows)
    # raw is the untouched response dict.
    assert result.raw is any_fixture
    # is_ai is consistent with the scalar verdict.
    assert result.is_ai == (result.prediction_short == "AI")


def test_window_fields_populated(load_fixture):
    """A parsed window carries the SCHEMA.md sub-fields with correct types."""
    result = parse_response(load_fixture("ai_slop"))
    win = result.windows[0]

    assert win.text.startswith("In today's fast-paced world")
    assert win.label == "AI-Generated"
    assert isinstance(win.ai_assistance_score, float)
    assert win.ai_assistance_score == pytest.approx(0.9939057230949402)
    assert win.confidence == "High"
    assert win.start_index == 0
    assert win.end_index == 340
    assert win.word_count == 45
    assert win.token_length == 66


# --- verdicts ---------------------------------------------------------------

def test_casual_text_is_human(load_fixture):
    result = parse_response(load_fixture("casual_text"))
    assert result.prediction_short == "Human"
    assert result.is_ai is False
    assert result.fraction_ai == 0.0


def test_ai_slop_is_ai(load_fixture):
    result = parse_response(load_fixture("ai_slop"))
    assert result.prediction_short == "AI"
    assert result.is_ai is True
    assert result.fraction_ai == 1.0


@pytest.mark.parametrize("name", AI_FIXTURES)
def test_known_ai_fixtures_classified_ai(name, load_fixture):
    assert parse_response(load_fixture(name)).is_ai is True


@pytest.mark.parametrize("name", HUMAN_FIXTURES)
def test_known_human_fixtures_classified_human(name, load_fixture):
    assert parse_response(load_fixture(name)).is_ai is False


# --- experimental_score arithmetic ------------------------------------------

def test_experimental_score_on_known_fixture(load_fixture):
    """ai_slop has fraction_ai=1.0, fraction_ai_assisted=0.0 -> score 1.0."""
    result = parse_response(load_fixture("ai_slop"))
    assert result.fraction_ai_assisted == 0.0
    assert result.experimental_score == pytest.approx(1.0)


def test_experimental_score_assisted_coefficient():
    """Verify the 0.5 weight on fraction_ai_assisted via a synthetic response."""
    synthetic = {
        "prediction_short": "AI",
        "fraction_ai": 0.4,
        "fraction_ai_assisted": 0.2,
        "fraction_human": 0.4,
        "windows": [],
        "version": "3.3.2",
    }
    result = parse_response(synthetic)
    # 0.4 + 0.5 * 0.2 == 0.5
    assert result.experimental_score == pytest.approx(0.5)


# --- tolerance: optional defaults, unknown keys, version drift --------------

def test_missing_optional_fractions_default_to_zero():
    minimal = {
        "prediction_short": "Human",
        "fraction_ai": 0.0,
        "windows": [],
    }
    result = parse_response(minimal)
    assert result.fraction_ai_assisted == 0.0
    assert result.fraction_human == 0.0
    assert result.version is None


def test_tolerates_unknown_keys_and_version_drift():
    drifted = {
        "prediction_short": "AI",
        "fraction_ai": 1.0,
        "fraction_ai_assisted": 0.0,
        "fraction_human": 0.0,
        "windows": [],
        "version": "9.9.9-future",
        "some_unmodeled_future_field": {"nested": [1, 2, 3]},
        "another_new_scalar": 42,
    }
    result = parse_response(drifted)
    assert result.version == "9.9.9-future"
    assert result.is_ai is True
    # Unknown keys survive on .raw for forward compatibility.
    assert result.raw["some_unmodeled_future_field"] == {"nested": [1, 2, 3]}


# --- schema enforcement -----------------------------------------------------

@pytest.mark.parametrize("missing", ["prediction_short", "fraction_ai", "windows"])
def test_missing_required_field_raises_schema_error(missing, load_fixture):
    """Removing any required field makes parse_response raise SchemaError."""
    data = copy.deepcopy(load_fixture("ai_slop"))
    del data[missing]
    with pytest.raises(SchemaError):
        parse_response(data)


def test_non_dict_payload_raises_schema_error():
    with pytest.raises(SchemaError):
        parse_response(["not", "a", "dict"])  # type: ignore[arg-type]


# --- client (offline; _post_json monkeypatched) -----------------------------

def test_score_returns_pangram_result(load_fixture, monkeypatch):
    """score() returns a PangramResult when _post_json yields a fixture dict."""
    fixture = load_fixture("ai_slop")
    captured = {}

    def fake_post(payload):
        captured["payload"] = payload
        return fixture

    client = PangramClient(api_key="test-key")
    monkeypatch.setattr(client, "_post_json", fake_post)

    result = client.score("In today's fast-paced world...")

    assert isinstance(result, PangramResult)
    assert result.prediction_short == "AI"
    assert result.is_ai is True
    # The request body uses the {"text": ...} contract.
    assert captured["payload"] == {"text": "In today's fast-paced world..."}


def test_score_maps_401_to_auth_error(monkeypatch):
    """A simulated HTTP 401 from _post_json surfaces as AuthError."""

    def boom_401(payload):
        raise urllib.error.HTTPError(
            url="https://text.api.pangram.com/v3",
            code=401,
            msg="Unauthorized",
            hdrs=None,  # type: ignore[arg-type]
            fp=None,
        )

    client = PangramClient(api_key="bad-key")
    monkeypatch.setattr(client, "_post_json", boom_401)

    with pytest.raises(AuthError):
        client.score("anything")


# --- SHOULD-7: impossible fractions are malformed responses -----------------

def test_fraction_out_of_range_raises_schema_error():
    """A fraction of 1.7 is impossible -> SchemaError (never experimental_score=1.7)."""
    impossible = {
        "prediction_short": "AI",
        "fraction_ai": 1.7,
        "fraction_ai_assisted": 0.0,
        "fraction_human": 0.0,
        "windows": [],
        "version": "3.3.2",
    }
    with pytest.raises(SchemaError):
        parse_response(impossible)


def test_optional_fraction_out_of_range_raises_schema_error():
    """An out-of-range *optional* fraction is also malformed -> SchemaError."""
    impossible = {
        "prediction_short": "AI",
        "fraction_ai": 1.0,
        "fraction_ai_assisted": 1.4,  # would push experimental_score to 1.7
        "fraction_human": 0.0,
        "windows": [],
    }
    with pytest.raises(SchemaError):
        parse_response(impossible)


def test_negative_fraction_raises_schema_error():
    """A negative fraction is out of [0.0, 1.0] -> SchemaError."""
    impossible = {
        "prediction_short": "Human",
        "fraction_ai": -0.1,
        "windows": [],
    }
    with pytest.raises(SchemaError):
        parse_response(impossible)


# --- SHOULD-7: drifted verdict labels normalize; unknowns raise -------------

def test_prediction_short_ai_generated_is_ai():
    """A drifted label 'AI Generated' normalizes to the AI verdict."""
    drifted = {
        "prediction_short": "AI Generated",
        "fraction_ai": 1.0,
        "windows": [],
    }
    result = parse_response(drifted)
    assert result.prediction_short == "AI"
    assert result.is_ai is True


@pytest.mark.parametrize("label", ["AI", "ai", "AI Generated", "ai-generated", " ai "])
def test_known_ai_label_variants_normalize_to_ai(label):
    result = parse_response({"prediction_short": label, "fraction_ai": 1.0, "windows": []})
    assert result.prediction_short == "AI"
    assert result.is_ai is True


@pytest.mark.parametrize("label", ["Human", "human", " HUMAN "])
def test_known_human_label_variants_normalize_to_human(label):
    result = parse_response({"prediction_short": label, "fraction_ai": 0.0, "windows": []})
    assert result.prediction_short == "Human"
    assert result.is_ai is False


@pytest.mark.parametrize(
    "label",
    [
        "Mixed",
        "mixed",
        " MIXED ",
        "AI Assisted",
        "ai-assisted",
        "Mixed AI and Human",
        "mixed_ai_and_human",
    ],
)
def test_known_mixed_label_variants_normalize_to_mixed(label):
    """Observed live 2026-07-11: /v3 returns 'Mixed' for part-human part-AI text."""
    result = parse_response({"prediction_short": label, "fraction_ai": 0.5, "windows": []})
    assert result.prediction_short == "Mixed"
    assert result.is_ai is False


def test_mixed_verdict_experimental_score_uses_raw_fractions():
    """Mixed is_ai stays False; experimental_score still composes from the raw
    fraction_ai / fraction_ai_assisted fields (never derived from the verdict
    label itself)."""
    result = parse_response(
        {
            "prediction_short": "Mixed",
            "fraction_ai": 0.4,
            "fraction_ai_assisted": 0.3,
            "windows": [],
        }
    )
    assert result.is_ai is False
    assert result.experimental_score == pytest.approx(0.4 + 0.5 * 0.3)


@pytest.mark.parametrize("label", ["Cyborg", "Ai-Human-Mixed", "mostly ai"])
def test_unknown_prediction_short_raises_schema_error(label):
    """An entirely unknown verdict token must raise, not silently become Human.

    Includes a near-miss ("Ai-Human-Mixed") that shares tokens with the known
    AI/Human/Mixed labels but isn't itself a recognized variant, to guard
    against the normalizer over-matching on substrings.
    """
    bogus = {
        "prediction_short": label,
        "fraction_ai": 0.5,
        "windows": [],
    }
    with pytest.raises(SchemaError) as exc_info:
        parse_response(bogus)
    assert exc_info.value.exit_code.name == "UNVERIFIED_SCHEMA"


# --- NICE-12: credit/quota status mapping in score() ------------------------

def _http_error(code: int):
    return urllib.error.HTTPError(
        url="https://text.api.pangram.com/v3",
        code=code,
        msg="simulated",
        hdrs=None,  # type: ignore[arg-type]
        fp=None,
    )


def test_score_maps_402_to_auth_error(monkeypatch):
    """HTTP 402 Payment Required (insufficient credits) -> AuthError (exit 3)."""

    def boom_402(payload):
        raise _http_error(402)

    client = PangramClient(api_key="out-of-credits")
    monkeypatch.setattr(client, "_post_json", boom_402)

    with pytest.raises(AuthError):
        client.score("anything")


@pytest.mark.parametrize("code", [401, 402])
def test_score_auth_family_codes_map_to_auth_error(code, monkeypatch):
    """Both 401 and 402 belong to the auth/credit family -> AuthError."""

    def boom(payload):
        raise _http_error(code)

    client = PangramClient(api_key="k")
    monkeypatch.setattr(client, "_post_json", boom)

    with pytest.raises(AuthError):
        client.score("anything")


@pytest.mark.parametrize("code", [429, 500, 503])
def test_score_transport_codes_map_to_transport_error(code, monkeypatch):
    """429 rate limit and 5xx server errors map to TransportError (exit 4)."""

    def boom(payload):
        raise _http_error(code)

    client = PangramClient(api_key="k")
    monkeypatch.setattr(client, "_post_json", boom)

    with pytest.raises(TransportError):
        client.score("anything")
