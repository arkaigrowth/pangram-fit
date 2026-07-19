"""Advisory style linter for the GENERIC humanizer (CONTRACT.md `linter.py`).

Mechanical "DE-AI writing tells" from
``dating-profile-lab/01-research/pangram-sdk.md`` §7, each implemented as a small
pure function ``fn(text) -> list[[start, end]]`` returning char-offset spans.

CRITICAL (red-team FATAL-1): this linter is **advisory only**. It is NOT a
trusted optimization gradient and carries NO aggregate ``tell_count`` objective.
Every :class:`Hint` is emitted with ``gradient_trusted=False`` until the eval
harness (PLAN §6.5) proves a per-rule correlation with the Pangram score. The
calling agent uses these hints as *suggestions*, never as a score to minimize.

Stdlib only. No embedded LLM. No network.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Callable


# --- Public datatype --------------------------------------------------------

@dataclass
class Hint:
    """One advisory style observation. ``spans`` are ``[start, end]`` char
    offsets into the linted text. ``gradient_trusted`` is always ``False`` in
    V1 (see module docstring)."""

    tell: str
    severity: str = "low"
    spans: list[list[int]] = field(default_factory=list)
    advice: str = ""
    gradient_trusted: bool = False

    def to_dict(self) -> dict:
        return {
            "tell": self.tell,
            "severity": self.severity,
            "spans": [[int(s), int(e)] for s, e in self.spans],
            "advice": self.advice,
            "gradient_trusted": bool(self.gradient_trusted),
        }


# --- Span helpers -----------------------------------------------------------

def _spans(matches) -> list[list[int]]:
    return [[m.start(), m.end()] for m in matches]


def _dedupe(spans: list[list[int]]) -> list[list[int]]:
    """Drop exact duplicates and spans that overlap an already-kept span.

    Keeps the earliest-starting span on overlap. Used by rules whose multiple
    patterns can match the same region of text.
    """
    if not spans:
        return []
    ordered = sorted({(int(s), int(e)) for s, e in spans})
    kept: list[list[int]] = []
    last_end = -1
    for s, e in ordered:
        if s >= last_end:
            kept.append([s, e])
            last_end = e
    return kept


# --- Compiled patterns ------------------------------------------------------

# §7.4: em-dash as the all-purpose connector (matches the em-dash and the rarer horizontal bar).
_EMDASH_RE = re.compile("[—―]")

# §7.2: "not just X, it's Y" / "not only ... but also" antithesis frame.
_NOTJUST_BUT_RE = re.compile(
    r"(?:it['’]?s |it is )?not (?:just|only)\b[^.?!]*?\bbut(?: also)?\b",
    re.IGNORECASE,
)
_NOTJUST_ITS_RE = re.compile(
    r"it['’]?s not\b[^.?!,]*,\s*it['’]?s\b",
    re.IGNORECASE,
)

# §7.3: triadic / rule-of-three lists ("adventurous, curious, and kind").
_R3_ITEM = r"[\w'’]+(?:[ ]+[\w'’]+){0,2}"
_RULE3_RE = re.compile(
    r"\b" + _R3_ITEM + r"\s*,\s*" + _R3_ITEM + r"\s*(?:,\s*)?(?:and|or)\s+" + _R3_ITEM,
    re.IGNORECASE,
)

# §7.8: LinkedIn diction (with common inflections).
_LINKEDIN_RE = re.compile(
    r"\b(?:"
    r"delv(?:e|es|ed|ing)|tapestr(?:y|ies)|testament|"
    r"navigat(?:e|es|ed|ing|ion)|journey(?:s|ed|ing)?|realm(?:s)?|"
    r"elevat(?:e|es|ed|ing|ion)|unlock(?:s|ed|ing)?|embark(?:s|ed|ing)?"
    r")\b",
    re.IGNORECASE,
)

# §7.9: empty intensifiers.
_INTENSIFIER_RE = re.compile(
    r"\b(?:truly|incredibly|deeply|genuinely|really|very|absolutely|extremely|"
    r"utterly|profoundly|immensely|totally|completely|super|remarkably|"
    r"exceptionally|wholeheartedly)\b",
    re.IGNORECASE,
)

# §7.5: hedging / qualifier soup (fires on density, not a lone hedge).
_HEDGE_RE = re.compile(
    r"\b(?:probably|fairly|kind of|sort of|i guess|i think|i suppose|maybe|"
    r"perhaps|somewhat|pretty much|more or less|arguably|relatively|a bit|"
    r"rather|i['’]?d say|i would say|i['’]?d probably)\b",
    re.IGNORECASE,
)

# §7.7: over-smooth transitions / connective glue.
_CONNECTIVE_RE = re.compile(
    r"\b(?:moreover|furthermore|additionally|in addition|consequently|therefore|"
    r"thus|hence|nevertheless|nonetheless|however|that being said|"
    r"on the other hand|in conclusion|ultimately|as such|whether it['’]?s)\b",
    re.IGNORECASE,
)

# §7.6: generic upbeat positivity boilerplate.
_POSITIVITY_RE = re.compile(
    r"(?:liv(?:e|ing) life to the fullest|good vibes(?: only)?|passionate about|"
    r"meaningful connection(?:s)?|fast[- ]paced world|life['’]s little moments|"
    r"living my best life|make memories|go-getter|love to laugh|down to earth|"
    r"happy-go-lucky)",
    re.IGNORECASE,
)

# §7.15: emoji as structure / garnish.
_EMOJI_RANGES = (
    "\U0001F300-\U0001FAFF"   # symbols & pictographs, emoticons, transport, supp.
    "\U00002600-\U000027BF"   # misc symbols + dingbats
    "\U00002300-\U000023FF"   # misc technical (watches, hourglasses, ...)
    "\U00002B00-\U00002BFF"   # arrows / stars
    "\U0001F1E6-\U0001F1FF"   # regional indicator (flag) letters
)
_EMOJI_CORE_RE = re.compile("[" + _EMOJI_RANGES + "]")
_EMOJI_RUN_RE = re.compile(
    "[" + _EMOJI_RANGES + "\U0000FE0F\U0000200D\U0001F3FB-\U0001F3FF]+"
)

# §7.14: contraction absence: expandable formal full-forms a person usually
# contracts. Only a tell when ZERO contractions appear anywhere in the text.
_CONTRACTION_RE = re.compile(r"\b\w+['’](?:t|re|ve|ll|d|m|s)\b", re.IGNORECASE)
_FULLFORM_RE = re.compile(
    r"\b(?:I am|it is|do not|does not|did not|cannot|can not|will not|would not|"
    r"should not|could not|you are|they are|we are|that is|there is|I have|"
    r"I will|I would|is not|are not|was not|were not|has not|have not|let us)\b",
    re.IGNORECASE,
)

# §7.12: listy "I love / I enjoy" stacking (3+ comma-separated items).
_LS_ITEM = r"[\w'’\-]+(?:[ ]+[\w'’\-]+){0,3}"
_ILOVE_RE = re.compile(
    r"\bI (?:love|enjoy|like|adore)\s+" + _LS_ITEM + r"(?:\s*,\s*" + _LS_ITEM + r"){2,}",
    re.IGNORECASE,
)


# --- Rule functions (each pure: text -> list[[start, end]]) ------------------

def em_dash_overuse(text: str) -> list[list[int]]:
    spans = _spans(_EMDASH_RE.finditer(text))
    return spans if len(spans) >= 2 else []


def not_just_x_but_y(text: str) -> list[list[int]]:
    spans = _spans(_NOTJUST_BUT_RE.finditer(text)) + _spans(_NOTJUST_ITS_RE.finditer(text))
    return _dedupe(spans)


def rule_of_three(text: str) -> list[list[int]]:
    return _dedupe(_spans(_RULE3_RE.finditer(text)))


def linkedin_diction(text: str) -> list[list[int]]:
    return _spans(_LINKEDIN_RE.finditer(text))


def empty_intensifiers(text: str) -> list[list[int]]:
    return _spans(_INTENSIFIER_RE.finditer(text))


def hedging_density(text: str) -> list[list[int]]:
    spans = _spans(_HEDGE_RE.finditer(text))
    return spans if len(spans) >= 2 else []


def connective_glue(text: str) -> list[list[int]]:
    return _spans(_CONNECTIVE_RE.finditer(text))


def generic_positivity(text: str) -> list[list[int]]:
    return _spans(_POSITIVITY_RE.finditer(text))


def emoji_as_structure(text: str) -> list[list[int]]:
    # A single emoji "where you'd actually text it" is fine; the tell is two or
    # more used as decoration/structure.
    if len(_EMOJI_CORE_RE.findall(text)) < 2:
        return []
    return _spans(_EMOJI_RUN_RE.finditer(text))


def contraction_absence(text: str) -> list[list[int]]:
    if _CONTRACTION_RE.search(text):
        return []
    return _spans(_FULLFORM_RE.finditer(text))


def i_love_stacking(text: str) -> list[list[int]]:
    return _dedupe(_spans(_ILOVE_RE.finditer(text)))


# --- Registry + advice ------------------------------------------------------

RULES: dict[str, Callable[[str], list]] = {
    "em_dash_overuse": em_dash_overuse,
    "not_just_x_but_y": not_just_x_but_y,
    "rule_of_three": rule_of_three,
    "linkedin_diction": linkedin_diction,
    "empty_intensifiers": empty_intensifiers,
    "hedging_density": hedging_density,
    "connective_glue": connective_glue,
    "generic_positivity": generic_positivity,
    "emoji_as_structure": emoji_as_structure,
    "contraction_absence": contraction_absence,
    "i_love_stacking": i_love_stacking,
}

ADVICE: dict[str, str] = {
    "em_dash_overuse": "Cap em-dashes near one. Swap for a period, comma, or line break.",
    "not_just_x_but_y": "Delete the antithesis frame. Keep only the concrete half.",
    "rule_of_three": "Cut the triad to one vivid item, or break the parallelism.",
    "linkedin_diction": "Swap LinkedIn-favorite words for plain, physical ones.",
    "empty_intensifiers": "Delete the adverb or replace it with a concrete fact.",
    "hedging_density": "Commit. Drop the qualifier soup; confidence reads human.",
    "connective_glue": "Delete the transition; let lines stand side by side.",
    "generic_positivity": "Replace the abstraction with one concrete, imperfect detail.",
    "emoji_as_structure": "Use zero or one emoji, placed where you'd actually text it.",
    "contraction_absence": "Use contractions and an aside. A bio is speech, not an essay.",
    "i_love_stacking": "Turn one item into a micro-story; drop the rest of the list.",
}


# --- Entry point ------------------------------------------------------------

def lint(text: str, config: dict | None = None) -> list[Hint]:
    """Run every enabled rule and return advisory hints.

    ``config`` (all keys optional)::

        {
          "disabled": ["em_dash_overuse", ...],  # these rules emit no hints
          "severity": {"linkedin_diction": "high", ...},  # per-rule override
        }

    Every returned :class:`Hint` has ``gradient_trusted=False`` and default
    severity ``"low"``. There is no aggregate score.
    """
    cfg = config or {}
    disabled = set(cfg.get("disabled") or [])
    severity_overrides = cfg.get("severity") or {}

    hints: list[Hint] = []
    for name, rule in RULES.items():
        if name in disabled:
            continue
        spans = rule(text)
        if not spans:
            continue
        hints.append(
            Hint(
                tell=name,
                severity=severity_overrides.get(name, "low"),
                spans=spans,
                advice=ADVICE.get(name, ""),
                gradient_trusted=False,
            )
        )
    return hints
