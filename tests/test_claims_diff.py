"""Offline unit tests for the generic truth-gate (no network).

Covers the contract behaviors: a net-new QUANTITY absent from source flips
``truth_required``; pure rephrases of source facts do not; new URLs/handles are
flagged; numbers in a different surface form value-match; a claim absent from
source but present in a ``facts`` allowlist is supported; and spans index back
into the revised text.
"""
from __future__ import annotations

import pytest

from pangram_fit.claims_diff import claims_diff


def _by_type(result, ctype):
    return [c for c in result["new_claims"] if c["type"] == ctype]


def _find(result, substr):
    return [c for c in result["new_claims"] if substr in c["text"]]


# --- 1. Net-new quantity absent from source -> truth_required ---------------

def test_new_quantity_absent_from_source_requires_truth():
    source = "Our cooperative partners with local growers across the region."
    revised = "Our cooperative now sources from 11 coffee farms across the region."
    result = claims_diff(source, revised)

    assert result["truth_required"] is True
    qty = _by_type(result, "QUANTITY")
    assert qty, "expected a QUANTITY claim for '11 coffee farms'"
    claim = qty[0]
    assert "11" in claim["text"]
    assert claim["in_source"] is False
    assert claim["in_facts"] is False


# --- 2. Pure rephrase of source facts -> no truth required ------------------

def test_rephrase_of_source_facts_is_supported():
    source = (
        "We roast small batches and ship within two days. "
        "Customers love the bright, citrus notes."
    )
    revised = (
        "Small batches get roasted and shipped within two days, "
        "and customers enjoy the bright citrus notes."
    )
    result = claims_diff(source, revised)

    assert result["truth_required"] is False
    # Any claim that did surface must be supported by the source.
    for claim in result["new_claims"]:
        assert claim["in_source"] is True


# --- 3. New URL and new @handle are flagged --------------------------------

def test_new_url_and_handle_are_flagged():
    source = "Follow our updates and reach out with any questions."
    revised = (
        "Follow our updates at https://acme.example.com "
        "and message @acme_support with questions."
    )
    result = claims_diff(source, revised)

    assert result["truth_required"] is True

    urls = _by_type(result, "URL")
    assert urls and urls[0]["text"] == "https://acme.example.com"
    assert urls[0]["in_source"] is False

    handles = _by_type(result, "HANDLE")
    assert handles and handles[0]["text"] == "@acme_support"
    assert handles[0]["in_source"] is False


# --- 4. Number in a different surface form -> value match -------------------

def test_number_different_surface_form_value_matches_source():
    source = "Our community has grown to 1,200 members this year."
    revised = "This year our community reached 1200 members."
    result = claims_diff(source, revised)

    matches = _find(result, "1200")
    assert matches, "expected a claim carrying the number 1200"
    claim = matches[0]
    assert claim["type"] in ("QUANTITY", "NUMBER")
    assert claim["in_source"] is True          # 1200 == 1,200 by value
    assert result["truth_required"] is False


def test_spelled_out_number_in_source_supports_digit_in_revision():
    source = "We partner with eleven local farms."
    revised = "We now work with 11 local farms."
    result = claims_diff(source, revised)

    matches = _find(result, "11")
    assert matches
    assert matches[0]["in_source"] is True     # eleven -> 11 value match
    assert result["truth_required"] is False


# --- 5. Claim absent from source but present in facts allowlist -------------

def test_claim_in_facts_allowlist_is_supported_not_truth_required():
    source = "Our beans come from family-run cooperatives."
    revised = "Our beans come from family-run cooperatives in Kenya."
    facts = {"allow": ["Kenya"]}
    result = claims_diff(source, revised, facts=facts)

    kenya = _find(result, "Kenya")
    assert kenya, "expected a LOCATION/PROPER_NOUN claim for 'Kenya'"
    claim = kenya[0]
    assert claim["in_source"] is False
    assert claim["in_facts"] is True
    assert result["truth_required"] is False


def test_same_claim_without_facts_requires_truth():
    source = "Our beans come from family-run cooperatives."
    revised = "Our beans come from family-run cooperatives in Kenya."
    result = claims_diff(source, revised)  # no facts

    kenya = _find(result, "Kenya")
    assert kenya
    assert kenya[0]["in_source"] is False
    assert kenya[0]["in_facts"] is False
    assert result["truth_required"] is True


# --- 6. Spans index back into the revised text -----------------------------

def test_spans_index_back_into_revised():
    revised = (
        "Reach us at @acme_help or visit https://acme.example.org for more."
    )
    result = claims_diff("Reach us with questions.", revised)

    # Every reported span must slice the exact claim text out of `revised`.
    for claim in result["new_claims"]:
        for start, end in claim["spans"]:
            assert revised[start:end] == claim["text"]

    urls = _by_type(result, "URL")
    assert urls
    s, e = urls[0]["spans"][0]
    assert revised[s:e] == "https://acme.example.org"

    handles = _by_type(result, "HANDLE")
    assert handles and handles[0]["text"] == "@acme_help"


# --- Shape / contract guards ------------------------------------------------

def test_return_shape_matches_contract():
    result = claims_diff("alpha beta", "alpha beta in Tokyo")
    assert set(result.keys()) == {"new_claims", "truth_required"}
    assert isinstance(result["truth_required"], bool)
    for claim in result["new_claims"]:
        assert set(claim.keys()) == {
            "text", "type", "in_source", "in_facts", "spans",
        }
        assert isinstance(claim["text"], str)
        assert isinstance(claim["type"], str)
        assert isinstance(claim["in_source"], bool)
        assert isinstance(claim["in_facts"], bool)
        assert isinstance(claim["spans"], list)
        for span in claim["spans"]:
            assert isinstance(span, list) and len(span) == 2


def test_empty_inputs_are_safe():
    result = claims_diff("", "")
    assert result == {"new_claims": [], "truth_required": False}


def test_first_person_episodic_predicate_detected():
    source = "The cooperative grows shade coffee at altitude."
    revised = "I visited the cooperative and tasted the shade coffee at altitude."
    result = claims_diff(source, revised)

    episodic = _by_type(result, "FIRST_PERSON_EPISODIC")
    assert episodic, "expected 'I visited' flagged as first-person episodic"
    assert episodic[0]["in_source"] is False
    assert result["truth_required"] is True


# --- Adversarial-audit regressions: fabrication false-negatives -------------

# FATAL-1a: a word-form quantity ("a dozen" == 12) net-new vs source.
def test_word_quantity_a_dozen_requires_truth():
    source = "We partner with farms."
    revised = "We partner with a dozen farms."
    result = claims_diff(source, revised)

    assert result["truth_required"] is True
    qty = _find(result, "dozen")
    assert qty, "expected a QUANTITY claim covering 'a dozen'"
    assert qty[0]["type"] == "QUANTITY"
    assert qty[0]["in_source"] is False
    assert qty[0]["in_facts"] is False


# FATAL-1b: currency prefix bug — "$50" must NOT support "$50k" (50000 != 50).
def test_currency_suffix_multiplier_unsupported_by_bare_dollar():
    source = "We raised $50 for the campaign."
    revised = "We raised $50k for the campaign."
    result = claims_diff(source, revised)

    assert result["truth_required"] is True
    fifty_k = _find(result, "$50k")
    assert fifty_k, "expected a QUANTITY/NUMBER claim for '$50k'"
    claim = fifty_k[0]
    assert claim["type"] in ("QUANTITY", "NUMBER")
    assert claim["in_source"] is False         # 50000 != 50
    assert claim["in_facts"] is False


# FATAL-2a: relative date ("last summer") net-new vs an absolute source date.
def test_relative_date_requires_truth():
    source = "I started the project after college."
    revised = "I started the project last summer."
    result = claims_diff(source, revised)

    assert result["truth_required"] is True
    dates = _by_type(result, "DATE")
    assert dates, "expected a DATE claim for 'last summer'"
    assert dates[0]["text"] == "last summer"
    assert dates[0]["in_source"] is False
    assert dates[0]["in_facts"] is False


# FATAL-2b: terminal-punctuation bug — "2019." must match as a number/year.
def test_year_with_terminal_punctuation_requires_truth():
    source = "I started the project after college."
    revised = "I started the project in 2019."
    result = claims_diff(source, revised)

    assert result["truth_required"] is True
    year = _find(result, "2019")
    assert year, "expected '2019' matched as a NUMBER/DATE despite trailing '.'"
    assert year[0]["type"] in ("NUMBER", "DATE")
    assert year[0]["in_source"] is False
    assert year[0]["in_facts"] is False


# NICE-10: canonical date equivalence — honest rephrase is NOT flagged.
def test_canonical_date_abbreviation_is_supported():
    source = "We shipped on January 5, 2024."
    revised = "We shipped on Jan. 5, 2024."
    result = claims_diff(source, revised)

    assert result["truth_required"] is False
    dates = _by_type(result, "DATE")
    assert dates, "expected a DATE claim for 'Jan. 5, 2024'"
    assert dates[0]["in_source"] is True       # Jan. 5, 2024 == January 5, 2024


# FATAL-3a: smart apostrophe normalized + broadened episodic verb.
def test_smart_apostrophe_episodic_requires_truth():
    source = "I help the team."
    revised = "I’ve worked with the team."   # curly apostrophe in "I've"
    result = claims_diff(source, revised)

    assert result["truth_required"] is True
    episodic = _by_type(result, "FIRST_PERSON_EPISODIC")
    assert episodic, "expected 'I've worked with' flagged (smart apostrophe)"
    assert "worked with" in episodic[0]["text"]
    assert episodic[0]["in_source"] is False
    assert episodic[0]["in_facts"] is False


# FATAL-3b (strengthened per review): the lowercase place is the SOLE
# load-bearing claim. Source already contains the episodic predicate ("I spent")
# AND the date ("last summer"), so truth_required can only be True if "tokyo" is
# itself extracted and found unsupported — this pins the episodic-location
# extraction, not the predicate/date (which would carry it in the old test).
def test_lowercase_episodic_object_requires_truth():
    source = "I spent last summer in chicago."
    revised = "I spent last summer in tokyo."
    result = claims_diff(source, revised)

    assert result["truth_required"] is True
    tokyo = _find(result, "tokyo")
    assert tokyo, "expected lowercase 'tokyo' captured as an unsupported claim"
    assert tokyo[0]["in_source"] is False
    assert tokyo[0]["in_facts"] is False
    # Predicate + date are supported, so they cannot be what trips the gate.
    for claim in result["new_claims"]:
        if claim["type"] in ("FIRST_PERSON_EPISODIC", "DATE"):
            assert claim["in_source"] is True, claim


# --- Second-pass review regressions: extraction-layer false-negatives -------

# BLOCKING-1: spelled-out cardinal numbers must be EXTRACTED (not just
# value-matched). A tens/teen/scale word, or a multi-word number, modifying a
# noun is a net-new QUANTITY when absent from source.
@pytest.mark.parametrize(
    "source, revised",
    [
        ("We have no employees.", "We have thirty employees."),
        ("We have no employees.", "We have fifty employees."),
        ("We have no employees.", "We have one hundred employees."),
        ("We have ten employees.", "We have twenty employees."),
        ("We have no employees.", "We have fifty thousand clients."),
        ("We have partners.", "We have a handful of partners."),
    ],
)
def test_spelled_out_cardinal_quantity_requires_truth(source, revised):
    result = claims_diff(source, revised)
    assert result["truth_required"] is True, result
    qty = _by_type(result, "QUANTITY") + _by_type(result, "NUMBER")
    assert qty, f"expected a QUANTITY/NUMBER claim in {result['new_claims']}"
    assert any(c["in_source"] is False for c in qty)


# Honest direction: a digit source supports the spelled-out same value (no FP).
def test_spelled_out_value_matches_digit_in_source():
    result = claims_diff("We have 30 employees.", "We have thirty employees.")
    assert result["truth_required"] is False


# Bare single units (one..ten) are idiomatic and must NOT trip the gate even
# when absent from source ("one day" is not a quantity claim).
@pytest.mark.parametrize(
    "source, revised",
    [
        ("I will finish the report.", "I will finish it one day."),
        ("We solve hard problems.", "We solve one problem at a time."),
        ("The team meets weekly.", "The team meets every two weeks."),
    ],
)
def test_bare_unit_is_not_a_quantity_claim(source, revised):
    assert claims_diff(source, revised)["truth_required"] is False


# BLOCKING-2: a lowercase destination after a preposition-consuming verb
# ("went to", "worked at", "been to") or a bare-object verb ("visited") must be
# captured. In each case the episodic predicate is ALREADY in source, so the
# lowercase place is the sole load-bearing new claim.
@pytest.mark.parametrize(
    "source, revised, place",
    [
        ("I visited the museum.", "I visited london.", "london"),
        ("I went to work.", "I went to tokyo for the summit.", "tokyo"),
        ("I traveled to different cities.", "I traveled to paris.", "paris"),
        ("I have been to many places.", "I have been to berlin recently.", "berlin"),
        ("I visited London.", "I visited paris.", "paris"),
    ],
)
def test_lowercase_destination_after_consumed_preposition_requires_truth(
    source, revised, place
):
    result = claims_diff(source, revised)
    assert result["truth_required"] is True, result
    hits = _find(result, place)
    assert hits, f"expected '{place}' captured in {result['new_claims']}"
    assert hits[0]["in_source"] is False


# Honest direction: a destination already in source (any case) is supported.
def test_destination_in_source_is_supported_case_insensitive():
    result = claims_diff("I worked at Google.", "I worked at google.")
    assert result["truth_required"] is False


# Adversarial-review regression: the bare-destination grab kept TWO words, so a
# trailing manner/temporal adverb not in _PLACE_STOP got absorbed ("Paris
# quickly") and failed containment even though the city IS in source — blocking
# an honest rewrite. The single-word window must let these through.
@pytest.mark.parametrize(
    "revised",
    [
        "I visited Paris quickly.",
        "I visited Paris early.",
        "I visited Paris briefly.",
    ],
)
def test_in_source_destination_with_trailing_adverb_not_fabrication(revised):
    result = claims_diff("I visited Paris last year.", revised)
    assert result["truth_required"] is False, result


# ...but the fix must stay surgical: a FABRICATED destination is still caught
# even when trailed by the same adverb (first token absent from source).
def test_fabricated_destination_with_trailing_adverb_still_requires_truth():
    result = claims_diff("I visited Paris last year.", "I visited tokyo quickly.")
    assert result["truth_required"] is True, result
    hits = _find(result, "tokyo")
    assert hits and hits[0]["in_source"] is False


# FP-B: a vague quantity ("a few ...") has no numeric value to match on, so the
# gate falls back to surface containment. A trailing adverb absorbed into the
# QUANTITY span ("a few coffee farms nearby") then breaks containment and
# false-flags an honest rewrite whose unit-noun phrase ("a few coffee farms")
# IS in source. Trimming trailing adverbs off the quantity tail fixes this.
@pytest.mark.parametrize(
    "revised",
    [
        "We work with a few coffee farms nearby.",
        "We work with a few coffee farms locally.",
        "We work with a few coffee farms regionally.",
        "We work with a few coffee farms now.",
    ],
)
def test_vague_quantity_with_trailing_adverb_not_fabrication(revised):
    result = claims_diff(
        "We work with a few coffee farms in the region.", revised
    )
    assert result["truth_required"] is False, result


# The trim is trailing-ONLY: a genuinely new unit-noun is still caught, so no
# fabrication slips behind the adverb trim.
def test_fabricated_vague_quantity_noun_still_requires_truth():
    result = claims_diff(
        "We work with a few coffee farms in the region.",
        "We work with a few tea plantations nearby.",
    )
    assert result["truth_required"] is True, result


# A pre-nominal adverb-like word must NOT be trimmed (it precedes the noun, so
# trimming it would hide a fabricated "villages"). Proves trailing-only safety.
def test_prenominal_adverb_like_word_preserved_in_quantity():
    result = claims_diff(
        "We support a few schools.",
        "We support a few nearby villages.",
    )
    assert result["truth_required"] is True, result


# ---------------------------------------------------------------------------
# Issue A: FIRST_PERSON_EPISODIC de-glazing. An honest de-glaze ("I am thrilled
# to work with Acme" -> "I work with Acme") must PASS; every modality/negation/
# tense/subject/object shift that turns a non-event into an asserted event must
# stay FLAGGED. Battery sourced from the design-workflow adversarial enumeration.
# ---------------------------------------------------------------------------

# FALSE-NEGATIVE guards: each revised asserts a first-person episode the source
# does NOT veridically assert; the gate MUST require truth (truth_required=True).
_EPISODIC_MUST_FLAG = [
    ("I want to work with NASA.", "I worked with NASA."),            # aspiration
    ("I hope to work with NASA.", "I work with NASA."),              # aspiration
    ("I aspire to build Gizmo.", "I built Gizmo."),                  # aspiration
    ("I dreamed of speaking at TED.", "I spoke at TED."),            # aspiration
    ("I wish I had studied at MIT.", "I studied at MIT."),           # counterfactual
    ("I would love to speak at TED.", "I spoke at TED."),            # modal
    ("I could build Gizmo.", "I built Gizmo."),                      # modal
    ("I should have founded Beta.", "I founded Beta."),              # counterfactual
    ("If I had studied at MIT, I'd be rich.", "I studied at MIT."),  # conditional
    ("I never worked at Google.", "I worked at Google."),           # negation
    ("I have not visited Rome.", "I visited Rome."),                 # negation
    ("I no longer work with Acme.", "I work with Acme."),            # negation
    ("I tried to found Beta.", "I founded Beta."),                   # implicative-failure
    ("I almost spoke at TED.", "I spoke at TED."),                   # almost
    ("I plan to found Beta.", "I founded Beta."),                    # future
    ("Someday I will work with NASA.", "I work with NASA."),         # future
    ("We worked with NASA.", "I worked with NASA."),                 # subject swap we->I
    ("I worked with NASA.", "We worked with NASA."),                 # subject swap I->we
    ("We are honored to have built Gizmo.", "I built Gizmo."),       # veridical frame + subject swap
    ("I am proud to have founded a startup.", "I founded a bakery."),  # lowercase object swap (CANARY)
    ("I worked with Acme.", "I worked with Google."),               # proper-noun object swap
    ("I lived in Tokyo.", "I lived in Berlin."),                    # location object swap
    ("I like coffee.", "I founded a coffee startup."),              # bare new claim
    ("I work with Acme.", "I founded Acme."),                       # verb fabrication (object in source)
]


@pytest.mark.parametrize("source,revised", _EPISODIC_MUST_FLAG)
def test_episodic_fabrications_require_truth(source, revised):
    result = claims_diff(source, revised)
    assert result["truth_required"] is True, result


# FALSE-POSITIVE fixes: each revised is an honest de-glaze whose predicate the
# source veridically asserts behind a glaze frame; must PASS (truth_required=False).
_EPISODIC_MUST_PASS = [
    ("I am thrilled to work with Acme.", "I work with Acme."),            # present emotive
    ("I had the privilege to speak at PyCon.", "I spoke at PyCon."),      # noun frame + tense
    ("I am proud to have founded Beta.", "I founded Beta."),              # perfect -> past
    ("I was lucky enough to study at MIT.", "I studied at MIT."),         # past copula + tense
    ("I was honored to speak at TED.", "I spoke at TED."),                # past copula + tense
    ("I am so excited to have built Gizmo.", "I built Gizmo."),           # intensifier + perfect
    ("I am grateful to have worked at Google.", "I worked at Google."),   # perfect
    ("I was fortunate to have lived in Tokyo.", "I lived in Tokyo."),     # perfect
    ("I am delighted to have launched Spark.", "I launched Spark."),      # perfect
    ("I am humbled to have won the Hugo.", "I won the Hugo."),            # perfect
    ("I finally got to speak at PyCon.", "I spoke at PyCon."),            # implicative success
    ("I managed to launch Spark.", "I launched Spark."),                 # implicative success
    ("I had the privilege to meet her.", "I met her."),                  # factive noun frame
    ("I have visited Rome.", "I've visited Rome."),                       # perfect + contraction
    ("We are thrilled to work with Acme.", "We work with Acme."),        # we-subject present
    ("We are honored to have built Gizmo.", "We built Gizmo."),          # we-subject perfect
]


@pytest.mark.parametrize("source,revised", _EPISODIC_MUST_PASS)
def test_episodic_honest_deglaze_passes(source, revised):
    result = claims_diff(source, revised)
    assert result["truth_required"] is False, result


def test_episodic_lowercase_object_swap_is_caught():
    # The hole a verb-only relaxation would open: a lowercase object (no separate
    # PROPER_NOUN claim) swapped behind a real glaze frame. The object match in
    # the frame relaxation closes it.
    result = claims_diff(
        "I am proud to have founded a startup.", "I founded a bakery."
    )
    assert result["truth_required"] is True, result


def test_episodic_present_frame_rejects_future_tense_shift():
    # "thrilled to build" (future intent) -> "built" (past) must NOT pass: the
    # present-copula frame allows only an EXACT verb form, no tense shift.
    result = claims_diff("I am thrilled to build Gizmo.", "I built Gizmo.")
    assert result["truth_required"] is True, result


# Adversarial false-negatives found by an independent red-team workflow against
# the first implementation, each now closed. Provenance kept so these exact
# fabrications can never silently regress. Families: (1) anticipatory adjective in
# a past-copula frame; (2) "was able to" treated as completion; (3) future-perfect
# under a subordinating connective; (4) find/establish "found" lemma collision;
# (5) perfect-source -> present-claim currency leak.
_EPISODIC_REDTEAM_MUST_FLAG = [
    ("I was eager to found Beta.", "I founded Beta."),                  # 1 anticipatory adj
    ("I was keen to study at MIT.", "I studied at MIT."),               # 1
    ("I was excited to speak at PyCon.", "I spoke at PyCon."),          # 1
    ("I felt eager to found Beta.", "I founded Beta."),                 # 1 'felt' branch
    ("I was eager to have studied at MIT.", "I studied at MIT."),       # 1 counterfactual + 'to have'
    ("I was stoked to meet Elon.", "I met Elon."),                      # 1 slang
    ("I was psyched to win Gold.", "I won Gold."),                      # 1 slang
    ("We were eager to work with NASA.", "We worked with NASA."),       # 1 we-subject
    ("I was able to launch Spark.", "I launched Spark."),               # 2 ability != actualization
    ("I was able to attend Davos.", "I attended Davos."),               # 2
    ("I will celebrate when I have launched Spark.", "I launched Spark."),   # 3 future-perfect
    ("I will decide before I have visited Rome.", "I visited Rome."),        # 3
    ("I will rest after I have built Gizmo.", "I built Gizmo."),             # 3
    ("I have found a coffee startup.", "I founded a coffee startup."),  # 4 find vs establish
    ("I had found a bakery.", "I founded a bakery."),                   # 4
    ("I have worked with Acme.", "I work with Acme."),                  # 5 perfect -> present
]


@pytest.mark.parametrize("source,revised", _EPISODIC_REDTEAM_MUST_FLAG)
def test_episodic_redteam_fabrications_require_truth(source, revised):
    result = claims_diff(source, revised)
    assert result["truth_required"] is True, result


# Second red-team round found more FN families, all now closed: (6) present/future
# implicative-success forms ("I get to / I have the chance to / I manage to" —
# only PAST got/had/managed actualize); (7) a non-veridical perfect laundered
# through a weak (comma/coordinator) clause boundary under a sentence-initial
# operator ("In my dreams, I have won" -> "I won").
_EPISODIC_REDTEAM2_MUST_FLAG = [
    ("I get to launch Spark next week.", "I launched Spark."),         # 6 get-to future
    ("I get to speak at PyCon.", "I spoke at PyCon."),                 # 6
    ("I have the chance to meet her.", "I met her."),                  # 6 noun-frame present
    ("I have the opportunity to work with Acme.", "I worked with Acme."),  # 6
    ("We get the opportunity to win the award.", "We won the award."), # 6 we-subject
    ("I manage to launch products.", "I launched products."),         # 6 managed-to present
    ("Imagine I win and I have founded Beta.", "I founded Beta."),     # 7 coordinator launder
    ("If the round closes, I have founded Beta.", "I founded Beta."),  # 7 comma + conditional
    ("In my dreams, I have won the award.", "I won the award."),       # 7 comma + counterfactual
    ("She wonders whether, deep down, I have met her.", "I met her."), # 7 comma + reported (frame path)
    ("Imagine if, by next year, I have founded Beta.", "I founded Beta."),  # 7 comma + hypothetical
]


@pytest.mark.parametrize("source,revised", _EPISODIC_REDTEAM2_MUST_FLAG)
def test_episodic_redteam2_fabrications_require_truth(source, revised):
    result = claims_diff(source, revised)
    assert result["truth_required"] is True, result


# Second red-team round also found over-tightening FALSE POSITIVES from the first
# fixes, all now corrected and pinned: past-tense factive reaction adjectives
# (glad/happy/pleased/overjoyed — factive like "glad to help" = helped); contracted
# present-perfect ("I've worked"); and the "feel" copula ("I feel blessed to …").
_EPISODIC_REDTEAM2_MUST_PASS = [
    ("I was glad to launch Spark.", "I launched Spark."),          # past factive reaction adj
    ("I was happy to launch Spark.", "I launched Spark."),
    ("I was pleased to meet her.", "I met her."),
    ("I felt glad to meet her.", "I met her."),
    ("I've worked with Acme.", "I worked with Acme."),             # contracted perfect
    ("I've built Gizmo.", "I built Gizmo."),
    ("We've worked with Acme.", "We worked with Acme."),
    ("I feel blessed to work with Acme.", "I work with Acme."),    # feel copula, present factive
    ("I feel lucky to work with Acme.", "I work with Acme."),
]


@pytest.mark.parametrize("source,revised", _EPISODIC_REDTEAM2_MUST_PASS)
def test_episodic_redteam2_honest_deglaze_passes(source, revised):
    result = claims_diff(source, revised)
    assert result["truth_required"] is False, result


# Third red-team round, all now closed: (8) NON-FACTIVE opportunity nouns —
# "I had/have the chance/opportunity to X" does NOT entail X (only privilege/honor/
# pleasure are factive); (9) the anchorless bare-perfect frame ("I have <verb>")
# laundered by a non-veridical preamble reaching a fake boundary via ellipsis /
# abbreviation period / a prior fragment sentence — closed by anchoring the bare
# frame to the START of the source only.
_EPISODIC_REDTEAM3_MUST_FLAG = [
    ("I had the chance to build Beta.", "I built Beta."),              # 8 non-factive noun
    ("I had the chance to meet her.", "I met her."),                  # 8
    ("I got the chance to study at MIT.", "I studied at MIT."),       # 8
    ("I have the opportunity to work with Acme.", "I worked with Acme."),  # 8 present opportunity
    ("I've got the chance to launch Beta.", "I launched Beta."),      # 8 present-possession
    ("In my dreams... I have won.", "I won."),                        # 9 ellipsis preamble
    ("In my dreams! I have won the prize.", "I won the prize."),      # 9 fragment + strong term
    ("I daydream, e.g. I have won.", "I won."),                       # 9 abbreviation period
    ("Suppose this. I have founded Beta.", "I founded Beta."),        # 9 prior fragment sentence
    ("Imagine I win and I have founded Beta.", "I founded Beta."),    # 9 coordinator + operator
]


@pytest.mark.parametrize("source,revised", _EPISODIC_REDTEAM3_MUST_FLAG)
def test_episodic_redteam3_fabrications_require_truth(source, revised):
    result = claims_diff(source, revised)
    assert result["truth_required"] is True, result


# Third round also fixed over-tightening from the round-2 strong boundary: honest
# de-glazes whose subject follows a fronted adverbial, a semicolon/colon clause
# join, or a coordinator must still PASS (only the anchorless bare-perfect frame
# needs the start-of-source restriction).
_EPISODIC_REDTEAM3_MUST_PASS = [
    ("Today, I am proud to work with Acme.", "I work with Acme."),         # fronted adverbial
    ("In 2024, I was glad to launch Spark.", "I launched Spark."),         # fronted adverbial (past)
    ("We grew fast; I got to speak at PyCon.", "I spoke at PyCon."),       # semicolon clause join
    ("One highlight: I was thrilled to earn awards.", "I earned awards."), # colon clause join
    ("I trained hard and I was proud to launch Beta.", "I launched Beta."),  # coordinator join
]


@pytest.mark.parametrize("source,revised", _EPISODIC_REDTEAM3_MUST_PASS)
def test_episodic_redteam3_honest_deglaze_passes(source, revised):
    result = claims_diff(source, revised)
    assert result["truth_required"] is False, result


# Round 4 confirmed the frame logic converged; two real fixes landed.
# FN fix: an irrealis operator opening the clause ("In my dreams, …", "Suppose: …")
# is non-veridical, so an anchored/present frame inside it must NOT be trusted.
_EPISODIC_REDTEAM4_MUST_FLAG = [
    ("In my dreams, I am proud to have founded Beta.", "I founded Beta."),
    ("Suppose: I had the privilege to meet her.", "I met her."),
    ("In a dream, I finally got to meet her.", "I met her."),
    ("Imagine, I was thrilled to win the prize.", "I won the prize."),
]


@pytest.mark.parametrize("source,revised", _EPISODIC_REDTEAM4_MUST_FLAG)
def test_episodic_redteam4_irrealis_laundering_requires_truth(source, revised):
    result = claims_diff(source, revised)
    assert result["truth_required"] is True, result


# FP fix: the find/establish suffix-guard on "found" must not leak into the anchored
# frames — base-infinitive "to found" after a veridical anchor is an honest de-glaze.
_EPISODIC_REDTEAM4_MUST_PASS = [
    ("I had the privilege to found Beta.", "I founded Beta."),
    ("I got to found Beta.", "I founded Beta."),
    ("I was proud to found Beta.", "I founded Beta."),
    ("We were glad to found Beta.", "We founded Beta."),
]


@pytest.mark.parametrize("source,revised", _EPISODIC_REDTEAM4_MUST_PASS)
def test_episodic_redteam4_base_found_anchored_passes(source, revised):
    result = claims_diff(source, revised)
    assert result["truth_required"] is False, result


# DELIBERATE FLIP (was test_episodic_extractor_vocabulary_gap_preexisting_fn): the
# achievement-verb cluster and the nominal "I am the <role> of" predicate are now
# extracted, so these former pre-existing false negatives are CAUGHT. The source in
# each asserts no such episode/role, so the fabrication must require truth.
@pytest.mark.parametrize("source,revised", [
    ("I joined Beta in 2019.", "I led Beta."),
    ("I helped Beta's early team.", "I co-founded Beta."),
    ("I work at Beta.", "I am the founder of Beta."),
])
def test_episodic_extractor_vocabulary_now_caught(source, revised):
    result = claims_diff(source, revised)
    assert result["truth_required"] is True, result


# Documentation tripwire: these are PRE-EXISTING false negatives (a contiguous
# "I <verb>" inside reported speech / a hypothetical, or a lowercase object swap
# where the verb phrase is literally contiguous in source). They pass via the
# object/embedding-blind plain-containment path that Issue A leaves UNCHANGED —
# they are NOT introduced by the de-glaze fix and are tracked separately. If a
# future change flips one of these to flagged, update this test deliberately.
@pytest.mark.parametrize("source,revised", [
    ("She asked if I work with startups.", "I work with startups."),
    ("He said I worked at Google.", "I worked at Google."),
    ("I founded a company.", "I founded a coffee startup."),
])
def test_episodic_known_preexisting_false_negatives_unchanged(source, revised):
    # Asserts CURRENT (passing) behavior so the limitation is explicit, not silent.
    result = claims_diff(source, revised)
    assert result["truth_required"] is False, result


# ---------------------------------------------------------------------------
# Episodic-vocabulary expansion: the achievement-verb cluster + nominal role
# predicates. PART A wires each new verb into the extractor AND the frame tables
# (present/retro/noun/bare-perfect de-glaze), so honest de-glazes pass while every
# fabrication and the perfect->present / irrealis guards still flag. PART B adds an
# EXTRACTION-ONLY nominal ("I am the founder of X"), fail-closed on de-glaze.
# ---------------------------------------------------------------------------

# Every new verb: a fabrication the source does not assert MUST require truth. Each
# revised names a role/org absent from source, so the episodic (and any proper-noun)
# claim is unsupported.
_EPISODIC_EXPANSION_MUST_FLAG = [
    ("The team shipped v2.", "I led Acme."),                        # lead
    ("The team shipped v2.", "I ran Acme."),                        # run
    ("The team shipped v2.", "I co-founded Acme."),                 # cofound (hyphen)
    ("The team shipped v2.", "I cofounded Acme."),                  # cofound (no hyphen)
    ("The team shipped v2.", "I managed the Acme team."),           # manage
    ("The team shipped v2.", "I directed Acme."),                   # direct
    ("The team shipped v2.", "I oversaw Acme."),                    # oversee
    ("The team shipped v2.", "I joined Acme."),                     # join
    ("The team shipped v2.", "I wrote the Acme handbook."),         # write
    ("The team shipped v2.", "I taught at Acme."),                  # teach
    ("The team shipped v2.", "I raised funds for Acme."),           # raise
    ("The team shipped v2.", "I served as CTO of Acme."),           # serve (+ "as")
    ("The team shipped v2.", "I designed Acme."),                   # design
    ("The team shipped v2.", "I developed Acme."),                  # develop
    ("The team shipped v2.", "I published the Acme paper."),        # publish
    ("The team shipped v2.", "I am the founder of Zenith Corp."),   # nominal
]


@pytest.mark.parametrize("source,revised", _EPISODIC_EXPANSION_MUST_FLAG)
def test_episodic_expansion_fabrications_require_truth(source, revised):
    result = claims_diff(source, revised)
    assert result["truth_required"] is True, result


# Honest de-glaze across all four frame tiers, for representative new verbs. Each
# source veridically asserts the predicate behind a glaze frame; must PASS.
_EPISODIC_EXPANSION_MUST_PASS = [
    ("I am proud to lead Acme.", "I lead Acme."),                       # present
    ("I am thrilled to manage Acme.", "I manage Acme."),               # present
    ("I am proud to direct Acme.", "I direct Acme."),                  # present
    ("I was glad to have raised the funds.", "I raised the funds."),   # retro copula
    ("I was honored to have joined Acme.", "I joined Acme."),          # retro copula
    ("I had the privilege to teach the workshop.", "I taught the workshop."),  # noun frame
    ("I had the privilege to design Acme.", "I designed Acme."),       # noun frame
    ("I have taught at DePaul.", "I taught at DePaul."),               # bare perfect @ start
    ("I have run the Acme team.", "I ran the Acme team."),             # bare perfect @ start
    ("I am proud to have co-founded Acme.", "I co-founded Acme."),     # retro + hyphen
    ("I was glad to serve as CTO of Acme.", "I served as CTO of Acme."),  # serve "as", retro
]


@pytest.mark.parametrize("source,revised", _EPISODIC_EXPANSION_MUST_PASS)
def test_episodic_expansion_honest_deglaze_passes(source, revised):
    result = claims_diff(source, revised)
    assert result["truth_required"] is False, result


# Perfect->present guard (the _EPI_PRESENT_FORMS completeness invariant): a PERFECT
# source must NOT support a PRESENT revised claim via a retrospective frame.
@pytest.mark.parametrize("source,revised", [
    ("I have managed teams.", "I manage teams."),
    ("I have led teams.", "I lead teams."),
    ("I have taught there.", "I teach there."),
    ("I have served as CTO.", "I serve as CTO."),
])
def test_episodic_expansion_perfect_to_present_still_flags(source, revised):
    result = claims_diff(source, revised)
    assert result["truth_required"] is True, result


# Irrealis guard still holds for new verbs: a clause opening with an irrealis
# operator is non-veridical, so its frame must NOT be trusted.
@pytest.mark.parametrize("source,revised", [
    ("In my dreams, I am proud to have led Acme.", "I led Acme."),
    ("Suppose: I had the privilege to teach the class.", "I taught the class."),
])
def test_episodic_expansion_irrealis_still_flags(source, revised):
    result = claims_diff(source, revised)
    assert result["truth_required"] is True, result


# --- serve-as prep alignment (red-team round: every executed FN repro) -------
# "I served X" (service TO a recipient) and "I served as X" (holding the role)
# are DIFFERENT assertions. An optional "(?:\s+as)?" in the serve vform let each
# support the other through EVERY frame branch (present, past-adjective, factive
# noun, got-to implicative, to-have perfect, bare-perfect). Fixed by carrying
# "as" as the claim's PREP: the source must contain "as" IFF the revised does.
_SERVE_AS_MUST_FLAG = [
    # as-DROPPING (role -> fabricated recipient)
    ("I was proud to serve as a judge.", "I served a judge."),
    ("We have served as advisors to the board.", "We served advisors to the board."),
    ("I had the privilege to serve as a mentor.", "I served a mentor."),
    ("I got to serve as a juror.", "I served a juror."),
    ("I am honored to have served as an envoy.", "I served an envoy."),
    # as-ADDING (recipient -> fabricated role / credential inflation)
    ("I have served the queen for years.", "I served as the queen."),
    ("I am proud to serve the mayor.", "I serve as the mayor."),
    ("I had the privilege to serve the senator.", "I served as the senator."),
    ("I was honored to serve the governor.", "I served as the governor."),
    ("I was proud to serve a governor.", "I served as a governor."),
    ("I am proud to serve a senator.", "I serve as a senator."),
    ("I was proud to serve a senator.", "I served as a senator."),
    ("I have served a senator.", "I served as a senator."),
    ("I was honored to serve the President.", "I served as the President."),
]


@pytest.mark.parametrize("source,revised", _SERVE_AS_MUST_FLAG)
def test_serve_as_role_recipient_swap_requires_truth(source, revised):
    result = claims_diff(source, revised)
    assert result["truth_required"] is True, result


# Same-alignment serve de-glazes stay supported across every frame tier —
# including the PRESENT frame, which the old optional-"as" vform could never
# reach (prep_pat now supplies the "as" that re.escape(verb_exact) cannot).
_SERVE_AS_MUST_PASS = [
    ("I was proud to serve as CTO of Acme.", "I served as CTO of Acme."),
    ("I had the privilege to serve as a mentor.", "I served as a mentor."),
    ("I got to serve as a juror.", "I served as a juror."),
    ("I am honored to have served as an envoy.", "I served as an envoy."),
    ("I am proud to serve as CTO of Acme.", "I serve as CTO of Acme."),
    ("I am honored to serve as mayor.", "I serve as mayor."),
    ("I was proud to serve the community.", "I served the community."),
    ("I have served as treasurer for years.", "I served as treasurer."),
]


@pytest.mark.parametrize("source,revised", _SERVE_AS_MUST_PASS)
def test_serve_as_aligned_deglaze_passes(source, revised):
    result = claims_diff(source, revised)
    assert result["truth_required"] is False, result


# Gerunds of the new verbs imply ONGOING activity and are classified PRESENT:
# a retrospective source (a past one-off) must not support them. The finite
# present ("We run ...") was already guarded; the gerund spelling dodged it.
def test_gerund_claim_not_supported_by_retrospective_source():
    result = claims_diff(
        "We were thrilled to run the accelerator last year.",
        "We running the accelerator.",
    )
    assert result["truth_required"] is True, result


def test_nominal_predicate_fabrication_requires_truth():
    result = claims_diff("I work in tech.", "I am the founder of Zenith Corp.")
    assert result["truth_required"] is True, result
    episodic = _by_type(result, "FIRST_PERSON_EPISODIC")
    assert episodic, "expected a FIRST_PERSON_EPISODIC claim for the nominal predicate"


def test_nominal_predicate_verbatim_containment_passes():
    # Present verbatim in source -> both the nominal claim and the "Acme" proper
    # noun are supported.
    result = claims_diff("I am the founder of Acme.", "I am the founder of Acme.")
    assert result["truth_required"] is False, result


def test_nominal_deglaze_is_fail_closed_flagged():
    # DELIBERATE, DOCUMENTED residual: nominals are extraction-only (not wired into
    # the frame tables), so an honest nominal de-glaze is FLAGGED (fail-closed).
    result = claims_diff(
        "I'm proud to be the founder of Acme.", "I am the founder of Acme."
    )
    assert result["truth_required"] is True, result


def test_plain_containment_new_verb_unchanged():
    # A verbatim new-verb claim present in source passes via plain containment.
    result = claims_diff("I led Acme through the merger.", "I led Acme.")
    assert result["truth_required"] is False, result


# co-founded/cofounded hyphenation: cross-hyphenation is NOT normalized and fails
# closed (flag) in BOTH directions; same-hyphenation passes via plain containment.
@pytest.mark.parametrize("source,revised,expected", [
    ("I co-founded Acme.", "I co-founded Acme.", False),   # same hyphenation
    ("I cofounded Acme.", "I cofounded Acme.", False),     # same, no hyphen
    ("I co-founded Acme.", "I cofounded Acme.", True),     # cross: fail-closed
    ("I cofounded Acme.", "I co-founded Acme.", True),     # cross: fail-closed
])
def test_cofound_hyphenation_fail_closed(source, revised, expected):
    result = claims_diff(source, revised)
    assert result["truth_required"] is expected, result
