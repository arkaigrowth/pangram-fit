"""Eval harness: the gate that earns the linter its gradient (PLAN §6.5).

The linter ships every hint as ``gradient_trusted=False``: it is advisory
hygiene until a rule is *empirically shown* to predict Pangram's score. This
module is that empiricism. Given a corpus of texts each paired with a Pangram
score, it measures, **per linter rule**, whether the rule's hit-density
correlates with the AI-score across the corpus, and decides which rules have
earned ``gradient_trusted=True``. The decision is persisted as a
``rules_validated.json`` payload (see :func:`build_rules_validated`).

Design notes
------------
- **Everything here is pure and offline**: stdlib + the offline linter only. No
  network, no API key, no corpus needed to import or unit-test it. The paid
  scoring step lives in the CLI (`eval` subcommand), which feeds this module
  ``(density, score)`` pairs. That split is deliberate: the correlation logic is
  the substance and must be testable without spending credits or owning a
  corpus.
- **A rule earns trust only on a POSITIVE correlation** (``r >= min_r``): the
  linter's premise is "this tell makes text read more like AI," so higher tell
  density must predict a *higher* AI score. A negative or near-zero correlation
  means removing the tell would not reliably lower the score, so the rule stays
  advisory. This is the conservative direction: we never promote a rule to a
  trusted gradient on weak evidence.
- **`support`** (how many samples actually triggered the rule) guards against a
  spuriously high ``r`` computed from one or two non-zero points.

This module GENERATES the validation verdict. Wiring the linter to *consume*
``rules_validated.json`` (flip ``gradient_trusted`` for validated rules) is a
deliberately separate, later step; it should only happen once a real corpus
has produced a verdict, so the linter never trusts rules validated against an
empty or synthetic set.
"""
from __future__ import annotations

from pangram_fit.linter import RULES, lint

#: Schema tag stamped on the persisted verdict, mirroring the envelope's
#: ``schema`` discipline so a future format change is detectable.
RULES_VALIDATED_SCHEMA = "pangram-fit/rules-validated/1"

#: Defaults for promotion. ``min_r`` is a deliberately modest bar (a moderate
#: positive correlation); ``min_support`` ensures the coefficient rests on more
#: than a couple of non-zero density points. Both are overridable from the CLI.
DEFAULT_MIN_R = 0.3
DEFAULT_MIN_SUPPORT = 3


def rule_densities(text: str, config: dict | None = None) -> dict:
    """Per-rule lint-hit density for ``text`` as hits-per-100-words.

    Returns a value for **every** rule in :data:`~pangram_fit.linter.RULES`
    (zero-filled), so corpus rows share a stable column set for correlation.
    Density (not a raw count) normalizes for sample length, so a long bland
    sample and a short bland sample are comparable.
    """
    words = max(len(text.split()), 1)
    counts = {name: 0 for name in RULES}
    for hint in lint(text, config):
        if hint.tell in counts:
            # One hint may carry several spans (e.g. three em-dashes); each span
            # is a separate occurrence of the tell.
            counts[hint.tell] += max(len(hint.spans), 1)
    return {name: (counts[name] / words) * 100.0 for name in RULES}


def _pearson(xs: list, ys: list):
    """Pearson correlation of two equal-length series, or ``None`` if undefined.

    ``None`` when fewer than two points or when either series has zero variance
    (a constant series has no correlation, not a correlation of zero).
    """
    n = len(xs)
    if n < 2 or len(ys) != n:
        return None
    mx = sum(xs) / n
    my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    syy = sum((y - my) ** 2 for y in ys)
    if sxx <= 0.0 or syy <= 0.0:
        return None
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    return sxy / ((sxx ** 0.5) * (syy ** 0.5))


def correlate_rules(samples: list) -> dict:
    """Per-rule correlation of hit-density with AI-score across the corpus.

    ``samples`` is a list of ``{"densities": {rule: float}, "score": float}``.
    Returns ``{rule: {"r", "n", "support", "direction"}}`` where ``r`` is the
    Pearson coefficient (rounded, or ``None`` if undefined), ``support`` is the
    number of samples in which the rule fired, and ``direction`` is
    ``"predicts_ai"`` (r>0), ``"predicts_human"`` (r<0), or ``"none"``.
    """
    scores = [s["score"] for s in samples]
    rule_names = sorted({r for s in samples for r in s.get("densities", {})})
    out: dict = {}
    for rule in rule_names:
        xs = [s.get("densities", {}).get(rule, 0.0) for s in samples]
        support = sum(1 for x in xs if x > 0.0)
        r = _pearson(xs, scores)
        out[rule] = {
            "r": (None if r is None else round(r, 4)),
            "n": len(samples),
            "support": support,
            "direction": (
                "predicts_ai" if (r is not None and r > 0)
                else "predicts_human" if (r is not None and r < 0)
                else "none"
            ),
        }
    return out


def decide_gradient_trust(
    correlations: dict,
    min_r: float = DEFAULT_MIN_R,
    min_support: int = DEFAULT_MIN_SUPPORT,
) -> dict:
    """Decide which rules earn ``gradient_trusted=True`` from their correlations.

    A rule is promoted iff its correlation is defined, positive, at least
    ``min_r``, AND it fired in at least ``min_support`` samples. Every other
    case (undefined r, too little support, weak/negative r) stays advisory.
    Returns ``{rule: {"gradient_trusted": bool, "reason": str}}``.
    """
    decisions: dict = {}
    for rule, c in correlations.items():
        r = c.get("r")
        support = c.get("support", 0)
        if r is None:
            trusted, reason = False, "undefined correlation (n<2 or zero variance)"
        elif support < min_support:
            trusted, reason = False, f"support {support} < min_support {min_support}"
        elif r < min_r:
            trusted, reason = (
                False,
                f"r {r} < min_r {min_r} (weak or wrong-direction correlation)",
            )
        else:
            trusted, reason = True, f"r {r} >= min_r {min_r} with support {support}"
        decisions[rule] = {"gradient_trusted": trusted, "reason": reason}
    return decisions


def build_rules_validated(
    correlations: dict,
    decisions: dict,
    *,
    n: int,
    min_r: float,
    min_support: int,
    source: str | None = None,
) -> dict:
    """Assemble the persisted ``rules_validated.json`` payload.

    Merges each rule's correlation stats with its trust decision under a single
    schema-tagged object. Rules are emitted sorted for stable diffs.
    """
    rules: dict = {}
    for rule in sorted(correlations):
        rules[rule] = {**correlations[rule], **decisions.get(rule, {})}
    return {
        "schema": RULES_VALIDATED_SCHEMA,
        "n": n,
        "thresholds": {"min_r": min_r, "min_support": min_support},
        "source": source,
        "rules": rules,
    }
