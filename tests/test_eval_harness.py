"""Tests for the §6.5 eval harness.

The correlation/decision logic is pure and is exercised here with synthetic
``(density, score)`` numbers — no linter, no network — because that is where the
substance lives. A separate CLI integration test proves the `eval` subcommand
wires corpus -> lint -> (stubbed) score -> correlate -> persisted verdict, with
the paid client monkeypatched to an offline stub so the suite never spends a
credit or touches the network.
"""
from __future__ import annotations

import json

import pytest

from pangram_fit import cli
from pangram_fit.eval_harness import (
    RULES_VALIDATED_SCHEMA,
    _pearson,
    build_rules_validated,
    correlate_rules,
    decide_gradient_trust,
    rule_densities,
)
from pangram_fit.linter import RULES
from pangram_fit.pangram_client import parse_response


# --- _pearson ---------------------------------------------------------------

def test_pearson_perfect_positive():
    assert _pearson([1, 2, 3, 4], [2, 4, 6, 8]) == pytest.approx(1.0)


def test_pearson_perfect_negative():
    assert _pearson([1, 2, 3, 4], [8, 6, 4, 2]) == pytest.approx(-1.0)


def test_pearson_zero_variance_is_none():
    # A constant series has no correlation (undefined), not a correlation of 0.
    assert _pearson([1, 1, 1], [1, 2, 3]) is None


def test_pearson_too_few_points_is_none():
    assert _pearson([1], [2]) is None


# --- rule_densities ---------------------------------------------------------

def test_rule_densities_covers_every_rule_zero_filled():
    d = rule_densities("plain neutral sentence with nothing special")
    assert set(d) == set(RULES)
    assert all(v >= 0.0 for v in d.values())


def test_rule_densities_empty_text_all_zero():
    d = rule_densities("")
    assert set(d) == set(RULES)
    assert all(v == 0.0 for v in d.values())


def test_rule_densities_flags_a_known_tell():
    # LinkedIn diction ("testament", "journey", "delve", "elevate", "embark")
    # reliably trips linkedin_diction (and a couple of neighbours).
    d = rule_densities(
        "It is a testament to the journey — we delve, elevate, and embark."
    )
    assert d["linkedin_diction"] > 0.0


# --- correlate_rules --------------------------------------------------------

def _samples(pairs):
    """pairs: list of (density_of_rule_A, score) -> sample dicts."""
    return [{"densities": {"rule_a": d, "rule_b": 0.0}, "score": s} for d, s in pairs]


def test_correlate_detects_positive_relationship():
    samples = _samples([(0.0, 0.1), (1.0, 0.4), (2.0, 0.7), (3.0, 1.0)])
    out = correlate_rules(samples)
    assert out["rule_a"]["r"] == pytest.approx(1.0)
    assert out["rule_a"]["direction"] == "predicts_ai"
    assert out["rule_a"]["support"] == 3  # three non-zero densities
    assert out["rule_a"]["n"] == 4


def test_correlate_flat_rule_is_undefined():
    samples = _samples([(0.0, 0.1), (0.0, 0.5), (0.0, 0.9)])
    # rule_b is constant-zero across the corpus -> no variance -> r is None.
    out = correlate_rules(samples)
    assert out["rule_b"]["r"] is None
    assert out["rule_b"]["direction"] == "none"
    assert out["rule_b"]["support"] == 0


# --- decide_gradient_trust --------------------------------------------------

def test_decision_promotes_strong_supported_positive_rule():
    corr = {"r1": {"r": 0.8, "n": 10, "support": 6, "direction": "predicts_ai"}}
    d = decide_gradient_trust(corr, min_r=0.3, min_support=3)
    assert d["r1"]["gradient_trusted"] is True


def test_decision_rejects_low_support_even_with_high_r():
    corr = {"r1": {"r": 0.99, "n": 10, "support": 2, "direction": "predicts_ai"}}
    d = decide_gradient_trust(corr, min_r=0.3, min_support=3)
    assert d["r1"]["gradient_trusted"] is False
    assert "support" in d["r1"]["reason"]


def test_decision_rejects_negative_correlation():
    # A tell that predicts HUMAN must not earn a gradient (wrong direction).
    corr = {"r1": {"r": -0.9, "n": 10, "support": 8, "direction": "predicts_human"}}
    d = decide_gradient_trust(corr, min_r=0.3, min_support=3)
    assert d["r1"]["gradient_trusted"] is False


def test_decision_rejects_undefined_correlation():
    corr = {"r1": {"r": None, "n": 10, "support": 0, "direction": "none"}}
    d = decide_gradient_trust(corr, min_r=0.3, min_support=3)
    assert d["r1"]["gradient_trusted"] is False


# --- build_rules_validated --------------------------------------------------

def test_build_rules_validated_shape():
    corr = {"r1": {"r": 0.8, "n": 5, "support": 4, "direction": "predicts_ai"}}
    dec = {"r1": {"gradient_trusted": True, "reason": "ok"}}
    payload = build_rules_validated(corr, dec, n=5, min_r=0.3, min_support=3, source="d")
    assert payload["schema"] == RULES_VALIDATED_SCHEMA
    assert payload["n"] == 5
    assert payload["thresholds"] == {"min_r": 0.3, "min_support": 3}
    assert payload["rules"]["r1"]["gradient_trusted"] is True
    assert payload["rules"]["r1"]["r"] == 0.8


# --- CLI `eval` integration (offline, stubbed client) -----------------------

class _MarkerScoreClient:
    """Offline stub: AI-score keyed off a sentinel so the corpus has variance."""

    def __init__(self, *args, **kwargs):
        pass

    def score(self, text):
        frac = 0.9 if "SLOP" in text else 0.1
        return parse_response({
            "prediction_short": "AI" if frac >= 0.5 else "Human",
            "fraction_ai": frac,
            "fraction_ai_assisted": 0.0,
            "fraction_human": 1.0 - frac,
            "windows": [{
                "text": text[:8], "label": "x", "ai_assistance_score": frac,
                "confidence": "High", "start_index": 0, "end_index": 8,
                "word_count": 1, "token_length": 1,
            }],
            "version": "3.3.2",
        })

    endpoint = "https://text.api.pangram.com/v3"


def _make_corpus(tmp_path):
    (tmp_path / "ai").mkdir()
    (tmp_path / "human").mkdir()
    (tmp_path / "ai" / "a.txt").write_text(
        "SLOP In today's fast-paced world we unlock synergy — truly, really.",
        encoding="utf-8",
    )
    (tmp_path / "ai" / "b.txt").write_text(
        "SLOP It is a testament to the journey — delve, elevate, embark.",
        encoding="utf-8",
    )
    (tmp_path / "human" / "c.txt").write_text("grabbed tacos after work, rained the whole walk home", encoding="utf-8")
    (tmp_path / "human" / "d.txt").write_text("my landlord still hasn't fixed the radiator, third week now", encoding="utf-8")
    (tmp_path / "human" / "e.txt").write_text("kid lost a tooth at dinner, very dramatic about it", encoding="utf-8")


def test_eval_cli_runs_offline_and_writes_verdict(tmp_path, monkeypatch, capsys):
    _make_corpus(tmp_path)
    out_path = tmp_path / "rules_validated.json"
    monkeypatch.setenv("PANGRAM_API_KEY", "test-key")
    monkeypatch.setattr(cli, "PangramClient", _MarkerScoreClient)

    code = cli.main(["eval", "--corpus-dir", str(tmp_path), "--out", str(out_path)])
    envelope = json.loads(capsys.readouterr().out)

    assert code == 0
    assert envelope["ok"] is True
    assert envelope["n"] == 5
    assert envelope["credits"] == 5  # one paid score per sample
    assert envelope["labels"] == {"ai": 2, "human": 3}
    assert set(envelope["rules"]) == set(RULES)
    assert isinstance(envelope["trusted_rules"], list)

    # the verdict file is written and well-formed
    persisted = json.loads(out_path.read_text(encoding="utf-8"))
    assert persisted["schema"] == RULES_VALIDATED_SCHEMA
    assert persisted["n"] == 5
    assert set(persisted["rules"]) == set(RULES)


def test_eval_cli_empty_corpus_is_bad_usage(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("PANGRAM_API_KEY", "test-key")
    monkeypatch.setattr(cli, "PangramClient", _MarkerScoreClient)
    code = cli.main(["eval", "--corpus-dir", str(tmp_path)])
    envelope = json.loads(capsys.readouterr().out)
    assert code == 2
    assert envelope["ok"] is False


def test_eval_cli_does_not_score_when_corpus_missing(tmp_path, monkeypatch, capsys):
    # No samples -> must fail BEFORE constructing/calling the paid client.
    class _Boom:
        def __init__(self, *a, **k):
            pass

        def score(self, text):  # pragma: no cover - reaching this IS the failure
            raise AssertionError("must not score an empty corpus")

        endpoint = "x"

    monkeypatch.setenv("PANGRAM_API_KEY", "test-key")
    monkeypatch.setattr(cli, "PangramClient", _Boom)
    code = cli.main(["eval", "--corpus-dir", str(tmp_path / "nope")])
    json.loads(capsys.readouterr().out)
    assert code == 2
