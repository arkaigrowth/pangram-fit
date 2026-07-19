"""Offline unit tests for the advisory style linter.

For every rule: one positive example that fires it and one clean example that
does not. Plus invariants: ``gradient_trusted`` is always ``False``, config can
disable a rule and override severity, an AI LinkedIn-voice paragraph trips many
rules while a terse human line trips none, and every span indexes back to the
offending substring. No network, no fixtures-of-truth needed.
"""
from __future__ import annotations

import pytest

from pangram_fit.linter import RULES, ADVICE, Hint, lint


# --- Per-rule positive/clean pairs ------------------------------------------
# (rule_name, fires_text, clean_text)
RULE_CASES = [
    (
        "em_dash_overuse",
        "Coffee — tea — water, in that order.",
        "Coffee, tea, water, in that order.",
    ),
    (
        "not_just_x_but_y",
        "It's not just coffee, it's a ritual.",
        "I take my coffee seriously.",
    ),
    (
        "rule_of_three",
        "I'm adventurous, curious, and kind.",
        "I'm adventurous and kind.",
    ),
    (
        "linkedin_diction",
        "Let me delve into the tapestry of my journey and unlock my potential.",
        "Let me dig into the story of my life and reach my goals.",
    ),
    (
        "empty_intensifiers",
        "I am truly, deeply, genuinely committed to this.",
        "I show up on time and finish what I start.",
    ),
    (
        "hedging_density",
        "I'd probably say I'm fairly into hiking, I guess.",
        "I hike every weekend.",
    ),
    (
        "connective_glue",
        "Moreover, I cook. Furthermore, I clean.",
        "I cook. I clean.",
    ),
    (
        "generic_positivity",
        "I'm passionate about meaningful connections and living life to the fullest.",
        "I fix bikes in the alley on Saturdays.",
    ),
    (
        "emoji_as_structure",
        "Adventure ✈️ Wine 🍷 Books 📚",
        "I like wine and a good book.",
    ),
    (
        "contraction_absence",
        "I am a developer. It is a good job. I do not enjoy meetings.",
        "I'm a developer. It's a good job.",
    ),
    (
        "i_love_stacking",
        "I love hiking, reading, and traveling.",
        "I love hiking.",
    ),
]


@pytest.mark.parametrize("name, fires_text, clean_text", RULE_CASES)
def test_rule_fires_on_positive(name, fires_text, clean_text):
    rule = RULES[name]
    assert rule(fires_text), f"{name} should fire on its positive example"


@pytest.mark.parametrize("name, fires_text, clean_text", RULE_CASES)
def test_rule_silent_on_clean(name, fires_text, clean_text):
    rule = RULES[name]
    assert rule(clean_text) == [], f"{name} should NOT fire on its clean example"


def test_registry_covers_all_eleven_rules():
    expected = {
        "em_dash_overuse",
        "not_just_x_but_y",
        "rule_of_three",
        "linkedin_diction",
        "empty_intensifiers",
        "hedging_density",
        "connective_glue",
        "generic_positivity",
        "emoji_as_structure",
        "contraction_absence",
        "i_love_stacking",
    }
    assert set(RULES) == expected
    assert len(RULES) == 11
    # Every rule case in this file targets a real registry entry.
    assert {name for name, _, _ in RULE_CASES} == expected
    # Every registered rule has advice copy.
    assert set(ADVICE) >= set(RULES)


# --- Span accuracy ----------------------------------------------------------

def test_spans_index_back_to_offending_substring():
    text = "Coffee — tea — water."
    hints = lint(text)
    em = next(h for h in hints if h.tell == "em_dash_overuse")
    assert em.spans, "em_dash_overuse produced no spans"
    for start, end in em.spans:
        assert text[start:end] == "—"


def test_spans_round_trip_for_linkedin_words():
    text = "We delve into the tapestry of this journey."
    spans = RULES["linkedin_diction"](text)
    got = {text[s:e].lower() for s, e in spans}
    assert {"delve", "tapestry", "journey"} <= got


def test_emoji_spans_each_point_at_an_emoji():
    text = "Go ✈️ Sip 🍷 Read 📚"
    spans = RULES["emoji_as_structure"](text)
    assert len(spans) == 3
    for s, e in spans:
        # Each run is non-empty and contains a non-ASCII (emoji) code point.
        frag = text[s:e]
        assert frag and any(ord(ch) > 0x2000 for ch in frag)


def test_single_emoji_does_not_fire():
    assert RULES["emoji_as_structure"]("Pour-over only, no exceptions 🍷") == []


# --- Advisory invariant: gradient_trusted is ALWAYS False -------------------

AI_LINKEDIN_PARAGRAPH = (
    "In today's fast-paced world, I am truly passionate about meaningful "
    "connections. It's not just about work, it's about the journey. I love "
    "hiking, reading, and traveling. Moreover, I delve into new tapestries of "
    "experience — embracing growth — and unlocking my potential. ✈️ 🍷 📚"
)

TERSE_HUMAN = "got the bike fixed. rode to the lake. swam in the freezing water."


def test_gradient_trusted_always_false_on_loaded_text():
    hints = lint(AI_LINKEDIN_PARAGRAPH)
    assert hints, "loaded AI paragraph should yield hints"
    assert all(h.gradient_trusted is False for h in hints)


def test_every_hint_defaults_to_low_severity():
    for h in lint(AI_LINKEDIN_PARAGRAPH):
        assert h.severity == "low"


def test_ai_paragraph_trips_many_rules_human_trips_few():
    ai_hints = lint(AI_LINKEDIN_PARAGRAPH)
    human_hints = lint(TERSE_HUMAN)
    assert len(ai_hints) >= 5, f"expected many tells, got {[h.tell for h in ai_hints]}"
    assert len(human_hints) <= 1, f"terse human tripped {[h.tell for h in human_hints]}"
    assert len(ai_hints) > len(human_hints)


def test_no_aggregate_score_field_on_hint():
    h = lint(AI_LINKEDIN_PARAGRAPH)[0]
    d = h.to_dict()
    assert "tell_count" not in d
    assert "score" not in d
    assert set(d) == {"tell", "severity", "spans", "advice", "gradient_trusted"}
    assert d["gradient_trusted"] is False


# --- Config: disable + severity override ------------------------------------

def test_config_disabled_removes_a_rule():
    full = lint(AI_LINKEDIN_PARAGRAPH)
    assert any(h.tell == "em_dash_overuse" for h in full)

    filtered = lint(AI_LINKEDIN_PARAGRAPH, {"disabled": ["em_dash_overuse"]})
    assert all(h.tell != "em_dash_overuse" for h in filtered)
    # Disabling one rule only drops that one rule.
    assert len(filtered) == len(full) - 1


def test_config_disable_multiple_rules():
    disabled = ["em_dash_overuse", "linkedin_diction", "i_love_stacking"]
    hints = lint(AI_LINKEDIN_PARAGRAPH, {"disabled": disabled})
    tells = {h.tell for h in hints}
    assert tells.isdisjoint(disabled)


def test_config_severity_override():
    hints = lint(AI_LINKEDIN_PARAGRAPH, {"severity": {"linkedin_diction": "high"}})
    linked = next(h for h in hints if h.tell == "linkedin_diction")
    assert linked.severity == "high"
    # Other rules keep the default severity.
    others = [h for h in hints if h.tell != "linkedin_diction"]
    assert all(h.severity == "low" for h in others)


def test_empty_text_yields_no_hints():
    assert lint("") == []


def test_hint_to_dict_shape_and_default():
    h = Hint(tell="em_dash_overuse", spans=[[0, 1]], advice="x")
    assert h.gradient_trusted is False
    assert h.severity == "low"
    assert h.to_dict() == {
        "tell": "em_dash_overuse",
        "severity": "low",
        "spans": [[0, 1]],
        "advice": "x",
        "gradient_trusted": False,
    }
