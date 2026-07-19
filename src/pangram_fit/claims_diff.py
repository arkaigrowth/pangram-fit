"""Generic deterministic truth-gate for authenticity rewrites.

The SOURCE text is its own allowlist: any factual claim that appears in the
``revised`` text but is absent from ``source`` (and absent from an optional,
additive ``facts`` allowlist) is treated as UNSUPPORTED. If any new claim is
unsupported, ``truth_required`` is True and the calling agent must verify or
drop it before shipping.

Detection is heuristic (stdlib ``re`` only): NO NER library, NO embedded LLM.
We surface candidate claims of these types found in ``revised``:
PROPER_NOUN, NUMBER, DATE, QUANTITY, URL, HANDLE, LOCATION, and
FIRST_PERSON_EPISODIC predicates ("I visited", "I worked at", ...). Each claim
is annotated with ``in_source`` / ``in_facts`` support flags and the character
spans where it occurs in ``revised``.

``in_source`` / ``in_facts`` use NORMALIZED containment: case-insensitive,
whitespace-collapsed, word-boundary aware. NUMBER and QUANTITY claims are
compared by numeric VALUE (so "1,200" supports "1200", and a spelled-out
"eleven" in the source supports a digit "11" in the revision); suffix
multipliers are parsed so "$50k" == 50000 != "$50". DATE claims are compared by
canonical (year, month, day) so "Jan. 5, 2024" supports "January 5, 2024".
Smart quotes are normalized before matching so "I've" (curly) is detected.
"""
from __future__ import annotations

import re

# --- Claim type priorities (higher wins when char spans overlap) ------------
_PRIORITY = {
    "URL": 100,
    "HANDLE": 95,
    "DATE": 90,
    "QUANTITY": 80,
    "FIRST_PERSON_EPISODIC": 70,
    "NUMBER": 60,
    "LOCATION": 50,
    "PROPER_NOUN": 40,
}

# --- Word sets --------------------------------------------------------------
# Single capitalized words that are common sentence-openers / function words
# and should NOT be treated as proper nouns on their own.
STOP_PROPER = {
    "i", "a", "an", "the", "we", "you", "he", "she", "it", "they",
    "this", "that", "these", "those",
    "my", "our", "your", "his", "her", "their", "its",
    "and", "but", "or", "so", "if", "when", "while", "because",
    "however", "therefore", "also", "then", "there", "here",
    "what", "why", "how", "who", "whom", "whose", "where", "which",
    "as", "at", "in", "on", "of", "to", "for", "with", "by", "from",
    "into", "onto", "off", "up", "down", "out", "over", "under",
    "is", "are", "was", "were", "be", "been", "being", "am",
    "do", "does", "did", "has", "have", "had",
    "will", "would", "can", "could", "should", "may", "might", "must", "shall",
    "today", "yesterday", "tomorrow", "now", "soon", "later",
    "always", "never", "often", "sometimes",
    "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday",
    "january", "february", "march", "april", "may", "june", "july",
    "august", "september", "october", "november", "december",
    "overall", "finally", "ultimately", "meanwhile", "instead", "still",
    "even", "just", "only",
    "both", "each", "every", "many", "most", "some", "few", "several",
    "all", "any", "no", "none",
    "after", "before", "during", "since", "until", "although", "though",
    "despite", "unlike", "like",
    "yes", "ok", "okay", "please", "thanks", "thank", "hi", "hello", "hey",
}

# Words that terminate a quantity's trailing noun phrase (function/temporal).
STOP_TAIL = {
    "a", "an", "the", "and", "or", "but", "of", "in", "on", "at", "to",
    "from", "for", "with", "by", "as",
    "is", "are", "was", "were", "be", "been", "being", "am",
    "do", "does", "did", "has", "have", "had",
    "that", "this", "these", "those", "last", "next", "ago", "since",
    "per", "each", "every",
    "when", "while", "which", "who", "whose", "where", "than", "then",
    "there", "here",
    "more", "over", "under", "about", "around", "because", "so", "across",
    "into", "through",
    "i", "we", "you", "he", "she", "it", "they", "my", "our", "your",
    "his", "her", "their",
    "will", "would", "can", "could", "should",
    "new", "other", "such", "only", "just", "very", "also",
    "out", "up", "down", "after", "before", "during", "still", "if", "not",
}

# --- Word -> number lexicon (for value matching across spelled-out forms) ---
_W_UNITS = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11,
    "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15,
    "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19,
}
_W_TENS = {
    "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60,
    "seventy": 70, "eighty": 80, "ninety": 90,
}
_W_SCALES = {"thousand": 1000, "million": 1_000_000, "billion": 1_000_000_000}

# Teens (11-19), tens, "hundred", and scales are reliably numeric as STANDALONE
# words. Bare units (zero..ten) are NOT extracted on their own; they are
# heavily idiomatic ("one day", "ten times", "one of") and would flood the gate
# with false positives. Units only count INSIDE a multi-word number
# ("one hundred", "five thousand"). The digit form ("10 employees") is unaffected.
_TEENS = {w for w, v in _W_UNITS.items() if v >= 11}
_NUM_WORDS = sorted(
    set(_W_UNITS) | set(_W_TENS) | {"hundred"} | set(_W_SCALES),
    key=len,
    reverse=True,
)

# Suffix multipliers for digit forms ("$50k" -> 50000, "2.5 million" -> ...).
_MULT = {
    "k": 1e3, "thousand": 1e3,
    "m": 1e6, "mm": 1e6, "million": 1e6,
    "b": 1e9, "bn": 1e9, "billion": 1e9,
}

# Month name / abbreviation -> month number (for canonical date equivalence).
_MONTH_NUM = {
    "january": 1, "jan": 1, "february": 2, "feb": 2, "march": 3, "mar": 3,
    "april": 4, "apr": 4, "may": 5, "june": 6, "jun": 6, "july": 7, "jul": 7,
    "august": 8, "aug": 8, "september": 9, "sep": 9, "sept": 9,
    "october": 10, "oct": 10, "november": 11, "nov": 11,
    "december": 12, "dec": 12,
}

# --- Smart-quote normalization (length-preserving so spans stay valid) ------
_SMART = {
    0x2018: "'", 0x2019: "'", 0x201A: "'", 0x201B: "'", 0x2032: "'",
    0x201C: '"', 0x201D: '"', 0x201E: '"', 0x201F: '"', 0x2033: '"',
}

# --- Compiled patterns ------------------------------------------------------
_URL_RE = re.compile(r"\b(?:https?://|www\.)[^\s<>()\[\]]+", re.I)
_HANDLE_RE = re.compile(r"(?<![\w@])@[A-Za-z0-9_]{2,}")

_MONTHS = (
    r"(?:January|February|March|April|May|June|July|August|September|"
    r"October|November|December|Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Sept|"
    r"Oct|Nov|Dec)"
)
_DATE_WORD_RE = re.compile(
    r"\b(?:"
    + _MONTHS + r"\.?\s+\d{1,2}(?:st|nd|rd|th)?(?:,?\s+\d{4})?"
    + r"|" + _MONTHS + r"\.?\s+\d{4}"
    + r"|\d{1,2}(?:st|nd|rd|th)?\s+" + _MONTHS + r"(?:,?\s+\d{4})?"
    + r")\b"
)
_DATE_NUM_RE = re.compile(
    r"\b(?:"
    + r"\d{4}-\d{1,2}-\d{1,2}"          # ISO 2021-03-04
    + r"|\d{1,2}:\d{2}(?:\s?[ap]\.?m\.?)?"  # 14:30 / 3:00pm
    + r"|\d{1,2}\s?[ap]\.?m\.?"         # 3pm / 3 p.m.
    + r")\b",
    re.I,
)
_ISO_DATE_RE = re.compile(r"\b\d{4}-\d{1,2}-\d{1,2}\b")
_ISO_FULL_RE = re.compile(r"\d{4}-\d{1,2}-\d{1,2}")

# Relative / deictic dates: "last summer", "next year", "yesterday",
# "two years ago", "3 weeks ago", ...
_REL_DATE_RE = re.compile(
    r"\b(?:"
    r"(?:last|next|this|past|coming)\s+"
    r"(?:spring|summer|fall|autumn|winter|year|month|week|weekend|"
    r"decade|night|morning|evening|quarter)"
    r"|yesterday|tonight|tomorrow"
    r"|(?:\d+|one|two|three|four|five|several|a\s+few|a\s+couple(?:\s+of)?)\s+"
    r"(?:years?|months?|weeks?|days?|decades?)\s+ago"
    r")\b",
    re.I,
)

# Token-boundary anchored number: a trailing "." is allowed only when it is NOT
# a decimal point (so "2019." matches the year 2019 but "3.14" stays whole).
_NUM_RE = re.compile(
    r"(?<![\w.])(\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)(?!\w)(?!\.\d)"
)
# Currency: anchor to the whole token and CONSUME an optional suffix multiplier
# so "$50k" is one token (value 50000), never a bare "$50" inside it.
_CURRENCY_RE = re.compile(
    r"(?<![\w.])[$€£]\s?"
    r"(?:\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)"
    r"(?:\s?(?:k|m|b|bn|mm)(?![a-z])|\s+(?:thousand|million|billion))?",
    re.I,
)
# Value extractor: a number with an optional suffix multiplier, used for
# numeric VALUE comparison of NUMBER/QUANTITY claims and the source value set.
_VAL_RE = re.compile(
    r"(\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)"
    r"(?:\s?(k|m|b|bn|mm)(?![a-z])|\s+(thousand|million|billion))?",
    re.I,
)

# Word-form quantities: "a dozen", "a couple", "a few", "dozens of",
# ordinals ("third"), etc. Captured as QUANTITY candidates (then noun-extended).
_WORD_QTY_RE = re.compile(
    r"\b(?:"
    r"(?:a|two|three|several|a\s+few)\s+dozen"
    r"|(?:dozens|hundreds|thousands|millions|scores)\s+of"
    r"|a\s+couple(?:\s+of)?"
    r"|a\s+few"
    r"|a\s+handful(?:\s+of)?"
    r"|a\s+bunch(?:\s+of)?"
    r"|(?:lots|loads|plenty|tons)\s+of"
    r"|a\s+(?:ton|number|host)\s+of"
    r"|myriad"
    r"|first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth|"
    r"eleventh|twelfth"
    r")\b",
    re.I,
)

# Spelled-out cardinal numbers: "thirty", "one hundred", "fifty thousand",
# "thirty-five". Longer alternatives first so "sixteen" wins over "six". Bare
# single units (one..ten) are filtered at EXTRACTION time (see _extract_candidates)
# so only tens/teens/scales or multi-word numbers become claims.
_WORD_NUM_RE = re.compile(
    r"\b(?:" + "|".join(_NUM_WORDS) + r")"
    r"(?:[\s\-]+(?:and[\s\-]+)?(?:" + "|".join(_NUM_WORDS) + r"))*\b",
    re.I,
)

_EPISODIC_RE = re.compile(
    r"\b(?:I|we)(?:'ve|'d)?\s+(?:"
    + "|".join([
        r"have\s+been\s+to", r"had\s+been\s+to", r"have\s+visited",
        r"been\s+to", r"visited",
        r"worked\s+(?:at|for|with)", r"work\s+(?:at|for|with)",
        r"lived\s+in", r"grew\s+up\s+in", r"studied\s+at", r"attended",
        r"met", r"built", r"founded", r"launched", r"started", r"created",
        r"earned", r"won", r"received", r"saw", r"spent",
        r"went\s+to", r"have\s+gone\s+to",
        r"spoke\s+(?:at|with)", r"traveled\s+to", r"travelled\s+to",
        # Episodic achievement-verb cluster. Present + past + participle forms are
        # ALL listed (unlike some legacy past-only entries) so a PRESENT de-glaze
        # ("I am proud to lead Acme" -> "I lead Acme") is extracted and can flip
        # in_source True via the present frame; the frame tables below are keyed
        # off these SAME verbs (invariant: extractor vocab == frame vocab).
        r"lead(?:s|ing)?", r"led", r"run(?:s|ning)?", r"ran",
        r"co-?found(?:s|ed|ing)?",
        r"manag(?:e|es|ed|ing)", r"direct(?:s|ed|ing)?",
        r"oversee(?:s|ing)?", r"oversaw", r"overseen",
        r"join(?:s|ed|ing)?", r"write(?:s|ing)?", r"wrote", r"written",
        r"teach(?:es|ing)?", r"taught", r"rais(?:e|es|ed|ing)",
        # "serve as <role>": consume "as" into the surface so the parser carries
        # it as the claim's PREP ("as" is in _EPI_PREPS); the frames then demand
        # "as" in the source exactly when the revised claim has it. "I served X"
        # (recipient) and "I served as X" (role) are DIFFERENT assertions and
        # must never support each other (red-team, both directions).
        r"serv(?:e|es|ed|ing)(?:\s+as)?",
        r"design(?:s|ed|ing)?", r"develop(?:s|ed|ing)?",
        r"publish(?:es|ing|ed)?",
    ])
    + r")\b",
    re.I,
)

# EXTRACTION-ONLY nominal predicate: "I am/was/have been the/a <role> of ...".
# Feeds the SAME FIRST_PERSON_EPISODIC type but is deliberately NOT wired into the
# frame-relaxation tables: a nominal de-glaze ("I'm proud to be the founder of X"
# -> "I am the founder of X") therefore stays FLAGGED (fail-closed; see residuals).
# The match ends at "of" (never consuming the org), so the org keeps its own
# PROPER_NOUN claim, which backstops the object-blind plain-containment check.
_EPISODIC_NOMINAL_RE = re.compile(
    r"\b(?:I|we)\s+(?:am|'m|was|were|are|'re|have\s+been|'ve\s+been)\s+"
    r"(?:the|a|an)\s+"
    r"(?:founders?|co-?founders?|CEO|CTO|COO|heads?|directors?|owners?|"
    r"creators?|authors?)\s+of\b",
    re.I,
)

# Within an episodic sentence, a place named after a preposition is a LOCATION
# claim even when lowercased (we rely on the episodic pattern, not capital case).
_EPI_LOC_RE = re.compile(
    r"\b(?:in|to|at|into|from)\s+"
    r"([A-Za-z][A-Za-z'\-]*(?:\s+[A-Za-z][A-Za-z'\-]*){0,2})",
    re.I,
)

# Verbs whose object is a bare destination/place with NO preposition in front of
# it ("I visited london"). Combined below with verbs that CONSUME their
# preposition ("went to", "worked at", "lived in"); in both cases _EPI_LOC_RE's
# preposition anchor is gone, so the lowercase place would otherwise slip the gate.
_BARE_OBJ_VERB_RE = re.compile(r"\b(?:visited|attended|toured)\b", re.I)

# Adverbs (temporal / manner / locative) that modify a verb, never part of a
# quantity's unit-noun phrase or a place name. Used to trim a TRAILING adverb
# off a QUANTITY span ("a few coffee farms nearby" -> "a few coffee farms") and
# to bound a bare place ("Paris quickly" -> "Paris"), so an honest rewrite that
# appends an adverb isn't false-flagged as introducing a new fact. The QUANTITY
# trim is trailing-only (see _quantity_tail): a pre-nominal use ("a few nearby
# farms") is preserved, so a fabricated trailing noun can never be hidden.
_TAIL_ADVERBS = frozenset({
    # temporal
    "recently", "again", "now", "soon", "lately", "today", "yesterday",
    "tomorrow", "once", "twice", "often", "sometimes", "regularly",
    "frequently", "daily", "weekly", "monthly", "annually", "yearly",
    "currently", "presently", "already", "early", "finally",
    # manner
    "briefly", "quickly", "directly", "personally", "actively",
    "successfully", "together", "alone", "quietly", "slowly", "carefully",
    # locative
    "nearby", "locally", "regionally", "nationally", "globally",
    "internationally", "worldwide", "everywhere", "elsewhere", "abroad",
    "overseas", "remotely", "online", "back",
})

# Words that must not be absorbed into a bare place name (function words +
# adverbs). Reuses STOP_TAIL (prepositions/conjunctions/determiners).
_PLACE_STOP = STOP_TAIL | _TAIL_ADVERBS
# Determiners that may precede a bare place ("went to the office") and are skipped.
_BARE_DET_RE = re.compile(
    r"\s+(?:(?:the|a|an|my|our|your|his|her|their|some|that|this)\s+)?", re.I
)
_BARE_WORD_RE = re.compile(r"[A-Za-z][A-Za-z'\-]*")

_LOCATION_RE = re.compile(
    # Case-insensitivity is scoped to the preposition only (so "In" matches at a
    # sentence start); the captured place name must keep real capitalization.
    r"\b(?i:in|near|from|throughout|across)\s+"
    r"([A-Z][a-zA-Z]+(?:\s+[A-Z][a-zA-Z]+)*)"
)
_PROPER_RE = re.compile(r"\b[A-Z][a-zA-Z]+(?:\s+[A-Z][a-zA-Z]+)*\b")

_WS_RE = re.compile(r"\s+")


# --- Normalization & numeric helpers ---------------------------------------

def _desmart(text: str) -> str:
    """Map curly quotes/apostrophes to ASCII (1:1, so char offsets are kept)."""
    return text.translate(_SMART)


def _norm(text: str) -> str:
    """Lowercase + collapse internal whitespace + strip."""
    return _WS_RE.sub(" ", text).strip().lower()


def _contains(norm_hay: str, surface: str) -> bool:
    """Word-boundary-aware normalized containment of ``surface`` in ``norm_hay``."""
    needle = _norm(surface)
    if not needle:
        return False
    left = r"(?<!\w)" if needle[0].isalnum() or needle[0] == "_" else ""
    right = r"(?!\w)" if needle[-1].isalnum() or needle[-1] == "_" else ""
    return re.search(left + re.escape(needle) + right, norm_hay) is not None


def _num_values(text: str) -> set:
    """Numeric values written in digit form, applying suffix multipliers.

    Handles thousands commas ("1,200" -> 1200) and suffix multipliers
    ("50k" -> 50000, "2.5 million" -> 2500000). Used for VALUE comparison so a
    larger token like "$50k" never matches a bare "$50".
    """
    out: set = set()
    for m in _VAL_RE.finditer(text):
        try:
            val = float(m.group(1).replace(",", ""))
        except ValueError:
            continue
        suf = m.group(2) or m.group(3)
        if suf:
            val *= _MULT[suf.lower()]
        out.add(val)
    return out


def _words_to_numbers(text: str) -> set:
    """Numeric values written in English words ("eleven" -> 11, "1.2k" excluded)."""
    tokens = re.findall(r"[a-z]+", text.lower())
    values: set = set()
    total = 0
    current = 0
    in_num = False
    for tok in tokens:
        if tok in _W_UNITS:
            current += _W_UNITS[tok]
            in_num = True
        elif tok in _W_TENS:
            current += _W_TENS[tok]
            in_num = True
        elif tok == "hundred":
            current = (current or 1) * 100
            in_num = True
        elif tok in _W_SCALES:
            total += (current or 1) * _W_SCALES[tok]
            current = 0
            in_num = True
        elif tok == "and" and in_num:
            continue
        else:
            if in_num:
                values.add(float(total + current))
                total = current = 0
                in_num = False
    if in_num:
        values.add(float(total + current))
    return values


def _value_set(text: str) -> set:
    return _num_values(text) | _words_to_numbers(text)


def _canon_date_one(surface: str):
    """Canonical (year, month, day) for a single calendar-date surface form.

    Returns ``None`` for non-calendar dates (relative phrases, bare times) so
    those fall back to plain containment. Month abbreviations and ordinal day
    suffixes are normalized, so "Jan. 5, 2024" == "January 5, 2024".
    """
    s = surface.strip()
    m = _ISO_FULL_RE.fullmatch(s)
    if m:
        y, mo, d = s.split("-")
        return (int(y), int(mo), int(d))
    low = s.lower().replace(".", " ").replace(",", " ")
    low = _WS_RE.sub(" ", low).strip()
    month = year = day = None
    for tok in low.split(" "):
        if not tok:
            continue
        if tok in _MONTH_NUM:
            month = _MONTH_NUM[tok]
            continue
        digits = re.sub(r"(st|nd|rd|th)$", "", tok)
        if digits.isdigit():
            n = int(digits)
            if len(digits) == 4:
                year = n
            elif day is None and 1 <= n <= 31:
                day = n
    if month is None:
        return None
    return (year, month, day)


def _date_canon_set(text: str) -> set:
    """All canonical calendar dates present in ``text``."""
    out: set = set()
    for rx in (_DATE_WORD_RE, _ISO_DATE_RE):
        for m in rx.finditer(text):
            c = _canon_date_one(m.group(0))
            if c is not None:
                out.add(c)
    return out


# --- Candidate extraction ---------------------------------------------------

def _quantity_tail(text: str, e: int):
    """Return the end offset of a quantity's unit/noun phrase after a number.

    ``e`` is the char offset just past the numeric token. Returns ``None`` when
    the number is bare (no trailing unit), else the offset where the quantity
    phrase ends.
    """
    tail = text[e:]
    pm = re.match(r"\s*%", tail)
    if pm:
        return e + pm.end()
    pm = re.match(r"\s+percent\b", tail, re.I)
    if pm:
        return e + pm.end()
    wm = re.match(r"\s+([A-Za-z]+(?:\s+[A-Za-z]+){0,2})", tail)
    if not wm:
        return None
    words = list(re.finditer(r"[A-Za-z]+", wm.group(1)))
    kept = 0
    for w in words:
        if w.group(0).lower() in STOP_TAIL:
            break
        kept += 1
    if kept == 0:
        return None
    # A unit-noun phrase never ends in an adverb. Trim trailing adverbs ONLY
    # ("a few coffee farms nearby" -> "a few coffee farms"), from the END, never
    # mid-phrase, so a pre-nominal adverb-like word ("a few nearby farms") is kept
    # and a fabricated trailing noun can never be hidden behind the trim.
    while kept > 0 and words[kept - 1].group(0).lower() in _TAIL_ADVERBS:
        kept -= 1
    if kept == 0:
        return None
    return e + wm.start(1) + words[kept - 1].end()


def _bare_place_after(seg: str):
    """Span (start, end) of a bare destination at the start of ``seg``, or None.

    Used when an episodic verb consumed its preposition ("went to", "worked at")
    or takes a bare object ("visited"); the place then has no preceding
    preposition for :data:`_EPI_LOC_RE` to anchor on. Skips a leading determiner,
    then keeps the single leading place word, stopping if it is a
    function/temporal word so "tokyo for the summit" -> "tokyo" and
    "berlin recently" -> "berlin".

    Only ONE word is kept, not two: a two-word window absorbed a trailing adverb
    ("Paris quickly", "Paris early"), emitting it as the surface and
    false-positiving honest rewrites where the real city IS in source. (Those
    adverbs now also live in :data:`_PLACE_STOP`, so a wider window would break
    on them too; words[:1] is the simpler, belt-and-suspenders guard.) A
    fabricated multi-word place is still caught via its first token (likewise
    absent from source), so the narrower window loses coverage only for the rare
    swap that shares a first token with an in-source place ("san diego" -> "san
    francisco"); an acceptable trade against blocking every "<place> <adverb>"
    honest edit.
    """
    det = _BARE_DET_RE.match(seg)
    i = det.end() if det else 0
    words = list(_BARE_WORD_RE.finditer(seg[i:]))
    kept: list = []
    for w in words[:1]:
        if w.group(0).lower() in _PLACE_STOP:
            break
        kept.append(w)
    if not kept:
        return None
    return (i + kept[0].start(), i + kept[-1].end())


def _extract_candidates(text: str) -> list:
    cands: list = []

    for m in _URL_RE.finditer(text):
        s, end = m.start(), m.end()
        while end > s and text[end - 1] in ".,;:!?\"')]}":
            end -= 1
        cands.append({"type": "URL", "start": s, "end": end})

    for m in _HANDLE_RE.finditer(text):
        cands.append({"type": "HANDLE", "start": m.start(), "end": m.end()})

    for rx in (_DATE_WORD_RE, _DATE_NUM_RE, _REL_DATE_RE):
        for m in rx.finditer(text):
            cands.append({"type": "DATE", "start": m.start(), "end": m.end()})

    for m in _CURRENCY_RE.finditer(text):
        cands.append({"type": "QUANTITY", "start": m.start(), "end": m.end()})

    for m in _NUM_RE.finditer(text):
        s, end = m.start(1), m.end(1)
        cands.append({"type": "NUMBER", "start": s, "end": end})
        qend = _quantity_tail(text, end)
        if qend is not None:
            cands.append({"type": "QUANTITY", "start": s, "end": qend})

    for m in _WORD_QTY_RE.finditer(text):
        s, end = m.start(), m.end()
        qend = _quantity_tail(text, end)
        cands.append({"type": "QUANTITY", "start": s, "end": qend or end})

    # Spelled-out cardinals ("thirty employees", "one hundred", "fifty thousand").
    # A bare single unit (one..ten) is skipped; only a tens/teen/scale word, or a
    # multi-word number, qualifies, to avoid idiomatic false positives.
    for m in _WORD_NUM_RE.finditer(text):
        s, end = m.start(), m.end()
        num_toks = [t for t in re.findall(r"[a-z]+", m.group(0).lower()) if t != "and"]
        multiword = len(num_toks) >= 2
        head = num_toks[0] if num_toks else ""
        qualifies = (
            multiword
            or head in _W_TENS
            or head in _W_SCALES
            or head == "hundred"
            or head in _TEENS
        )
        if not qualifies:
            continue
        qend = _quantity_tail(text, end)
        if qend is not None:
            cands.append({"type": "QUANTITY", "start": s, "end": qend})
        else:
            cands.append({"type": "NUMBER", "start": s, "end": end})

    episodic_spans: list = []
    for m in _EPISODIC_RE.finditer(text):
        cands.append({
            "type": "FIRST_PERSON_EPISODIC", "start": m.start(), "end": m.end(),
        })
        episodic_spans.append((m.start(), m.end(), m.group(0)))

    # Nominal predicates ("I am the founder of ..."). NOT added to episodic_spans:
    # they drive no LOCATION/bare-place extraction, and (having no _EPI_LEMMA entry)
    # they fall back to object-blind plain containment only, never the frame path.
    for m in _EPISODIC_NOMINAL_RE.finditer(text):
        cands.append({
            "type": "FIRST_PERSON_EPISODIC", "start": m.start(), "end": m.end(),
        })

    # Places named inside an episodic sentence. Two anchors:
    #   (a) preposition-anchored ("spent ... in tokyo")  -> _EPI_LOC_RE
    #   (b) bare destination when the verb consumed its preposition ("went to
    #       paris", "worked at google") or takes a bare object ("visited london")
    for es, ee, verb in episodic_spans:
        stop = re.search(r"[.!?]", text[ee:])
        seg_end = ee + (stop.start() if stop else len(text) - ee)
        seg = text[ee:seg_end]
        for lm in _EPI_LOC_RE.finditer(seg):
            cands.append({
                "type": "LOCATION",
                "start": ee + lm.start(1),
                "end": ee + lm.end(1),
            })
        parts = verb.rstrip().rsplit(None, 1)
        last = parts[-1].lower() if parts else ""
        if last in ("to", "at", "in", "into") or _BARE_OBJ_VERB_RE.search(verb):
            bp = _bare_place_after(seg)
            if bp is not None:
                cands.append({
                    "type": "LOCATION", "start": ee + bp[0], "end": ee + bp[1],
                })

    for m in _LOCATION_RE.finditer(text):
        cands.append({"type": "LOCATION", "start": m.start(1), "end": m.end(1)})

    for m in _PROPER_RE.finditer(text):
        surface = m.group(0)
        if " " not in surface and surface.lower() in STOP_PROPER:
            continue
        cands.append({"type": "PROPER_NOUN", "start": m.start(), "end": m.end()})

    return cands


def _resolve_overlaps(cands: list) -> list:
    """Greedily keep highest-priority, then longest, non-overlapping claims."""
    ordered = sorted(
        cands,
        key=lambda c: (-_PRIORITY[c["type"]], -(c["end"] - c["start"]), c["start"]),
    )
    accepted: list = []
    for c in ordered:
        if any(
            not (c["end"] <= a["start"] or c["start"] >= a["end"])
            for a in accepted
        ):
            continue
        accepted.append(c)
    return accepted


def _facts_allow(facts) -> list:
    """Extract the additive allowlist strings from an optional ``facts`` arg."""
    if not facts:
        return []
    if isinstance(facts, dict):
        allow = facts.get("allow")
        if isinstance(allow, (list, tuple)):
            return [str(x) for x in allow]
        if isinstance(allow, str):
            return [allow]
        out: list = []
        for v in facts.values():
            if isinstance(v, str):
                out.append(v)
            elif isinstance(v, (list, tuple)):
                out.extend(str(x) for x in v if isinstance(x, (str, int, float)))
        return out
    if isinstance(facts, (list, tuple)):
        return [str(x) for x in facts]
    return []


# --- FIRST_PERSON_EPISODIC de-glazing support (Issue A) ---------------------
# A de-glazed episodic claim ("I work with Acme", "I spoke at PyCon") asserts the
# SAME thing the source already states behind a glaze frame ("I am thrilled to
# work with Acme", "I had the privilege to speak at PyCon"). The plain containment
# in _supported misses it because the contiguous "I <verb>" surface is broken by
# the intervening frame, so an honest de-glaze false-positives the gate.
#
# This adds an ADDITIVE relaxation, gated to be fail-closed in BOTH error
# directions:
#   * It can only flip in_source False -> True (it never tightens), so it adds NO
#     new FALSE POSITIVES.
#   * It accepts a de-glaze only when the SOURCE asserts the same first-person
#     predicate behind a CLOSED whitelist of VERIDICAL frames, with (a) the
#     subject pronoun matching (I vs we) at a clause boundary, (b) the OBJECT
#     matching (so a lowercase object-swap "founded a startup" -> "founded a
#     bakery" can't slip), and (c) verb-tense tolerance ONLY in retrospective
#     frames. Any non-veridical operator (want/would/never/if/tried/almost/will…)
#     is absent from the whitelist, so the anchored match fails -> the claim stays
#     FLAGGED. Net: NO new FALSE NEGATIVES.
#
# NOTE: pre-existing limitations this does NOT change (additive, so untouched):
# plain containment remains object-blind and embedding-blind, so a contiguous
# "I <verb>" inside reported speech / a question / a hypothetical ("she asked if
# I work with startups") or a contiguous-verb lowercase object-swap ("I founded a
# company" -> "I founded a coffee startup") remains a pre-existing false negative.
# Those are NOT introduced here and are tracked separately from Issue A.
#
# ACCEPTED RESIDUALS, hardened over multiple adversarial red-team rounds. Accepted
# residuals listed below are either fail-closed (safe FP) or contrived/out-of-subsystem:
#   * Nominal de-glaze FP (NEW, accepted fail-closed): the nominal predicate
#     ("I am the founder of X") is EXTRACTION-ONLY, deliberately NOT wired into the
#     frame tables, so an honest nominal de-glaze ("I'm proud to be the founder of X"
#     -> "I am the founder of X") is FLAGGED. Wiring "be the <role> of" into the frame
#     layer is out of scope; fail-closed (safe FP) is the chosen design.
#   * co-founded/cofounded hyphenation: cross-hyphenation is NOT normalized. A source
#     "co-founded" does not textually contain a revised "cofounded" (nor via any
#     frame), so the mismatch flags (fail-closed). Same-hyphenation passes normally.
#   * Extractor-vocabulary gap (NARROWED): the achievement cluster (led/ran/
#     co-founded/managed/directed/oversaw/joined/wrote/taught/raised/served/designed/
#     developed/published) and the nominal "I am the <role> of" are now extracted and,
#     for the verbs, frame-relaxed. A first-person achievement verb STILL outside the
#     list (e.g. "headed", deliberately excluded for motion/role ambiguity) yields no
#     episodic claim and rides the shared proper-noun. Detector-coverage gap, not this
#     relaxation.
#   * Cross-SENTENCE operator: an operator as its own complete sentence governing the
#     next ("Suppose this. I have founded Beta."), beyond a clause-local gate.
#   * Trailing irrealis suffix ("I have built Beta in my dreams." -> "I built Beta").
#   * Embedded bare-perfect FP ("I'm proud to say I have founded Beta." -> blocked):
#     the bare frame is start-anchored, so an inner perfect after a factive matrix is
#     over-blocked. Fail-closed (safe), not a leak.

# Per-lemma inflection alternations, keyed off the SAME verbs as _EPISODIC_RE
# (adds no verb the gate did not already recognize). Used to match the source in
# a retrospective frame across an honest tense shift (speak -> spoke).
_EPI_VERB_FORMS = {
    "work": r"work(?:s|ed|ing)?",
    "visit": r"visit(?:s|ed|ing)?",
    "live": r"liv(?:e|es|ed|ing)",
    "study": r"stud(?:y|ies|ied|ying)",
    "attend": r"attend(?:s|ed|ing)?",
    "meet": r"(?:meet(?:s|ing)?|met)",
    "build": r"(?:build(?:s|ing)?|built)",
    # require a suffix: bare "found" is also the past participle of "find", and
    # "I have found a startup" (discovered) must NOT support "I founded a startup"
    # (established) via the bare-perfect frame. Red-team: lemma collision.
    "found": r"found(?:s|ed|ing)",
    "launch": r"launch(?:es|ed|ing)?",
    "start": r"start(?:s|ed|ing)?",
    "create": r"creat(?:e|es|ed|ing)",
    "earn": r"earn(?:s|ed|ing)?",
    "win": r"(?:win(?:s|ning)?|won)",
    "receive": r"receiv(?:e|es|ed|ing)",
    "see": r"(?:see(?:s|ing)?|saw|seen)",
    "spend": r"(?:spend(?:s|ing)?|spent)",
    "speak": r"(?:speak(?:s|ing)?|spoke|spoken)",
    "grow": r"(?:grow(?:s|ing)?|grew|grown)",
    "travel": r"travel(?:s|ed|led|ing|ling)?",
    # Achievement-verb cluster (mirrors the _EPISODIC_RE additions verb-for-verb).
    "lead": r"(?:lead(?:s|ing)?|led)",
    "run": r"(?:run(?:s|ning)?|ran)",
    # Both hyphenations accepted here so a same-hyphenation source frame aligns.
    # No find/found-style collision: there is no "cofind", so the base needs no
    # disambiguating suffix. Cross-hyphenation (source vs revised) is NOT
    # normalized and fails closed (flag); see the hyphenation note in residuals.
    "cofound": r"co-?found(?:s|ed|ing)?",
    "manage": r"manag(?:e|es|ed|ing)",
    "direct": r"direct(?:s|ed|ing)?",
    "oversee": r"(?:oversee(?:s|ing)?|oversaw|overseen)",
    "join": r"join(?:s|ed|ing)?",
    "write": r"(?:write(?:s|ing)?|wrote|written)",
    "teach": r"(?:teach(?:es|ing)?|taught)",
    "raise": r"rais(?:e|es|ed|ing)",
    # NO optional "as" here: "as" is carried as the claim's PREP (see _EPI_PREPS)
    # so the frame demands it in the source IFF the revised claim has it. An
    # optional "as" on the source side let "serve as a judge" support a revised
    # "I served a judge" AND "serve the governor" support "I served as the
    # governor"; role<->recipient fabrication in BOTH directions (red-team).
    "serve": r"serv(?:e|es|ed|ing)",
    "design": r"design(?:s|ed|ing)?",
    "develop": r"develop(?:s|ed|ing)?",
    "publish": r"publish(?:es|ing|ed)?",
}
# Surface verb token -> canonical lemma, for parsing the revised claim's verb.
# Verbs/idioms not listed (e.g. "been to") simply skip the relaxation and fall
# back to plain containment: a safe no-op, never a new pass.
_EPI_LEMMA = {
    "work": "work", "works": "work", "worked": "work", "working": "work",
    "visit": "visit", "visits": "visit", "visited": "visit", "visiting": "visit",
    "live": "live", "lives": "live", "lived": "live", "living": "live",
    "study": "study", "studies": "study", "studied": "study", "studying": "study",
    "attend": "attend", "attends": "attend", "attended": "attend", "attending": "attend",
    "meet": "meet", "meets": "meet", "met": "meet", "meeting": "meet",
    "build": "build", "builds": "build", "built": "build", "building": "build",
    "found": "found", "founds": "found", "founded": "found", "founding": "found",
    "launch": "launch", "launches": "launch", "launched": "launch", "launching": "launch",
    "start": "start", "starts": "start", "started": "start", "starting": "start",
    "create": "create", "creates": "create", "created": "create", "creating": "create",
    "earn": "earn", "earns": "earn", "earned": "earn", "earning": "earn",
    "win": "win", "wins": "win", "won": "win", "winning": "win",
    "receive": "receive", "receives": "receive", "received": "receive", "receiving": "receive",
    "see": "see", "sees": "see", "saw": "see", "seen": "see", "seeing": "see",
    "spend": "spend", "spends": "spend", "spent": "spend", "spending": "spend",
    "speak": "speak", "speaks": "speak", "spoke": "speak", "spoken": "speak", "speaking": "speak",
    "grow": "grow", "grows": "grow", "grew": "grow", "grown": "grow", "growing": "grow",
    "travel": "travel", "travels": "travel", "traveled": "travel", "travelled": "travel",
    "traveling": "travel", "travelling": "travel",
    "lead": "lead", "leads": "lead", "led": "lead", "leading": "lead",
    "run": "run", "runs": "run", "ran": "run", "running": "run",
    "co-found": "cofound", "cofound": "cofound", "co-founds": "cofound",
    "cofounds": "cofound", "co-founded": "cofound", "cofounded": "cofound",
    "co-founding": "cofound", "cofounding": "cofound",
    "manage": "manage", "manages": "manage", "managed": "manage", "managing": "manage",
    "direct": "direct", "directs": "direct", "directed": "direct", "directing": "direct",
    "oversee": "oversee", "oversees": "oversee", "oversaw": "oversee",
    "overseen": "oversee", "overseeing": "oversee",
    "join": "join", "joins": "join", "joined": "join", "joining": "join",
    "write": "write", "writes": "write", "wrote": "write", "written": "write",
    "writing": "write",
    "teach": "teach", "teaches": "teach", "taught": "teach", "teaching": "teach",
    "raise": "raise", "raises": "raise", "raised": "raise", "raising": "raise",
    "serve": "serve", "serves": "serve", "served": "serve", "serving": "serve",
    "design": "design", "designs": "design", "designed": "design", "designing": "design",
    "develop": "develop", "develops": "develop", "developed": "develop",
    "developing": "develop",
    "publish": "publish", "publishes": "publish", "published": "publish",
    "publishing": "publish",
}
# "as" is reachable only from the serve surface ("I served as"): every other
# extractor entry either consumes its own preposition (at/for/with/in/to) or
# ends at the verb, so adding it here cannot affect other lemmas.
_EPI_PREPS = {"at", "for", "with", "to", "in", "into", "on", "as"}
# Present-tense (base / 3rd-singular) surface forms. A present-tense revised verb
# is NOT de-glazed via a retrospective frame: de-glazing a glaze frame yields a
# PAST claim ("I spoke"), so a present claim ("I work with") must be supported by
# a present source, not by "I have worked with" (red-team: perfect->present leak).
_EPI_PRESENT_FORMS = {
    "work", "works", "visit", "visits", "live", "lives", "study", "studies",
    "attend", "attends", "meet", "meets", "build", "builds", "found", "founds",
    "launch", "launches", "start", "starts", "create", "creates", "earn",
    "earns", "win", "wins", "receive", "receives", "see", "sees", "spend",
    "spends", "speak", "speaks", "grow", "grows", "travel", "travels",
    "lead", "leads", "run", "runs", "co-found", "cofound", "co-founds",
    "cofounds", "manage", "manages", "direct", "directs", "oversee", "oversees",
    "join", "joins", "write", "writes", "teach", "teaches", "raise", "raises",
    "serve", "serves", "design", "designs", "develop", "develops", "publish",
    "publishes",
    # Gerunds of the achievement cluster count as PRESENT: unlike the legacy
    # vocabulary, the new extractor entries match bare -ing forms ("we running
    # the accelerator"), which imply ONGOING activity; a retrospective source
    # ("were thrilled to run ... last year") must not support them (red-team).
    # Strictly tightening: classifying as present only removes frame paths.
    "leading", "running", "co-founding", "cofounding", "managing", "directing",
    "overseeing", "joining", "writing", "teaching", "raising", "serving",
    "designing", "developing", "publishing",
}

# Closed glaze vocabularies, in three FACTIVITY tiers (red-team round 2 split):
#   ADJ_PRESENT: factive even in the PRESENT copula ("I am proud to work with");
#   ADJ_PAST   : also factive under a PAST copula ("I was glad to launch" entails
#                 the launch, like "glad to help" = helped), but ambiguous in the
#                 present ("I am happy to help" can be a future offer), so these
#                 are trusted only in the was/were/felt frame;
#   ADJ_ANY    : also reaches the "to HAVE <verb>" perfect frame ("excited to have
#                 built"); "excited" is anticipatory bare ("excited to launch" is
#                 pre-event) so it lives ONLY here.
# Purely desiderative adjectives (eager/keen/stoked/psyched) are EXCLUDED from all
# tiers: they never entail completion even with "have".
_EPI_INTENS = (r"(?:so|very|truly|really|incredibly|deeply|extremely|genuinely|"
               r"absolutely|super|quite|beyond|especially|particularly|forever)")
_EPI_ADJ_PRESENT = (r"(?:thrilled|proud|honou?red|grateful|humbled|blessed|"
                    r"privileged|fortunate|lucky|thankful|delighted)")
_EPI_ADJ_PAST = (r"(?:thrilled|proud|honou?red|grateful|humbled|blessed|privileged|"
                 r"fortunate|lucky|thankful|delighted|glad|happy|pleased|overjoyed)")
_EPI_ADJ_ANY = (r"(?:thrilled|proud|honou?red|grateful|humbled|blessed|privileged|"
                r"fortunate|lucky|thankful|delighted|glad|happy|pleased|overjoyed|"
                r"excited)")
# FACTIVE opportunity nouns only: "I had the privilege/honor/pleasure to X" entails
# X. chance/opportunity/luck/fortune/joy are NON-factive ("I had the chance to X but
# didn't"), so they are EXCLUDED; an opportunity is not an actualization (red-team).
_EPI_NOUN = r"(?:privilege|honou?r|pleasure)"

# PRESENT frame: present copula (incl. "feel") + present-factive adjective + "to"
# (NO "have"). The verb form must match EXACTLY here, so "thrilled to build" ->
# "built" (a future->past shift) does NOT match and stays flagged.
_EPI_PRESENT_GAP = (
    r"(?:am|is|are|'m|'re|'s|feel|feels)\s+(?:" + _EPI_INTENS + r"\s+)?" +
    _EPI_ADJ_PRESENT + r"(?:\s+enough)?\s+to\s+"
)
# ANCHORED retrospective frames: each carries a veridical LEXICAL anchor, a factive
# adjective, an actualized "had/got the privilege to", or an implicative-success verb
# (got/managed to), so it may match at any clause boundary. Every implicative trigger
# is PAST/perfect only: "was able to", present get/gets/getting/manage/manages, and the
# present-possession "have got the chance" all express opportunity/ability/habit, NOT
# actualization, and are EXCLUDED (red-team). The bare-perfect frame ("have <verb>")
# is NOT here; it has no veridical anchor, so it is matched separately and only at the
# very start of the source (see _episodic_frame_supported), to deny a non-veridical
# preamble ("In my dreams... I have won") a fake assertion.
_EPI_RETRO_GAP = r"(?:" + "|".join([
    r"(?:was|were|felt)\s+(?:" + _EPI_INTENS + r"\s+)?" + _EPI_ADJ_PAST +
    r"(?:\s+enough)?\s+to\s+(?:have\s+)?",
    r"(?:am|is|are|'m|'re|'s|was|were|have\s+been|has\s+been|'ve\s+been|"
    r"had\s+been|feel|felt|feels)\s+(?:" + _EPI_INTENS + r"\s+)?" + _EPI_ADJ_ANY +
    r"(?:\s+enough)?\s+to\s+have\s+",
    r"(?:had|got|gotten|(?:have|has|had|'ve|'d)\s+(?:had|gotten))\s+"
    r"(?:the|a|an)\s+" + _EPI_NOUN + r"\s+(?:of|to)\s+(?:have\s+)?",
    r"(?:finally\s+)?(?:got|gotten)\s+to\s+(?:have\s+)?",
    r"managed\s+to\s+(?:have\s+)?",
]) + r")"
# The anchorless bare-perfect gap, matched only at the start of the source.
_EPI_BARE_PERFECT_GAP = r"(?:have|has|had|'ve|'d)\s+"

# A clause that OPENS with one of these irrealis operators is non-veridical, so a
# frame inside it is not a real assertion ("In my dreams, I am proud to have founded
# Beta" / "Suppose: I had the privilege to meet her"). The bare-perfect frame is
# already protected by its start-of-source anchor; this guards the anchored/present
# frames against the same laundering through a weak (comma/colon/coordinator) boundary.
_EPI_IRREALIS_RE = re.compile(
    r"\b(?:imagine|imagining|suppose|supposing|pretend|pretending|envision|"
    r"daydream|daydreaming|fantasize|fantasise|hypothetically|"
    r"in\s+(?:my|our|your|his|her|their|a)\s+(?:dreams?|fantas(?:y|ies)|head|"
    r"imagination)|in\s+theory|on\s+paper|what\s+if|if\s+only|i\s+wish|we\s+wish|"
    r"in\s+a\s+perfect\s+world)\b",
    re.I,
)


def _parse_episodic_claim(surface):
    """Parse a revised episodic surface ("I work with", "I've visited") into
    ``(subject, lemma, verb_exact, prep)`` or ``None`` if it is not a recognized
    first-person verb the relaxation handles.
    """
    s = _norm(surface)
    m = re.match(r"^(i|we)(?:'ve|'d)?\s+", s)
    if not m:
        return None
    subj = m.group(1)
    rest = re.sub(r"^(?:have|has|had)\s+", "", s[m.end():])
    toks = rest.split()
    if not toks:
        return None
    lemma = _EPI_LEMMA.get(toks[0])
    if lemma is None:
        return None
    prep = toks[1] if len(toks) > 1 and toks[1] in _EPI_PREPS else None
    return subj, lemma, toks[0], prep


def _episodic_frame_supported(subj, lemma, verb_exact, prep, obj_norm, norm_hay):
    """True if ``norm_hay`` (source) asserts the same first-person predicate
    behind a closed veridical frame: ``<subj@boundary> <frame> <verb>[ prep][ obj]``.
    """
    vforms = _EPI_VERB_FORMS[lemma]
    prep_pat = (r"\s+" + re.escape(prep)) if prep else ""
    obj_pat = (r"\s+" + re.escape(obj_norm)) if obj_norm else ""
    tail_end = r"(?:\b|$)"
    # A present-tense revised verb ("I work with") may only be supported by the
    # present-copula frame (exact verb), never by a retrospective frame; else a
    # past/perfect source ("I have worked with") would over-support a current
    # claim. A past/perfect revised verb may use either frame.
    present_only = verb_exact in _EPI_PRESENT_FORMS
    # The bare-perfect frame needs the "found" suffix to dodge the find/establish
    # collision ("I have found a startup"), but an ANCHORED frame is already veridical,
    # so the base infinitive is honest there ("I had the privilege to found Beta").
    anchored_vforms = r"found(?:s|ed|ing)?" if lemma == "found" else vforms
    # ANCHORED frames carry a veridical lexical anchor (factive adjective / actualized
    # noun / implicative-success verb), so they may match at any clause boundary.
    anchored = re.compile(
        r"^(?:" + _EPI_RETRO_GAP + r")(?:" + anchored_vforms + r")" + prep_pat + obj_pat + tail_end
    )
    present = re.compile(
        r"^(?:" + _EPI_PRESENT_GAP + r")" + re.escape(verb_exact) + prep_pat + obj_pat + tail_end
    )
    # The BARE-PERFECT frame ("I have <verb>") has no anchor, so a non-veridical
    # preamble can scope it ("In my dreams... I have won" -> "I won"). It is matched
    # ONLY when the subject is at the very start of the source, denying any preamble.
    bare = re.compile(
        r"^(?:" + _EPI_BARE_PERFECT_GAP + r")(?:" + vforms + r")" + prep_pat + obj_pat + tail_end
    )
    # Do NOT consume a contracted perfect ('ve/'d) into the subject token: leaving it
    # in the tail lets the bare-perfect frame match it ("I've worked with Acme").
    for sm in re.finditer(r"\b" + subj + r"\b", norm_hay):
        left = norm_hay[:sm.start()].rstrip()
        at_start = not left
        # Anchored/present frames accept a loose clause boundary (sentence/clause
        # punctuation or a coordinator), so honest fronted adverbials ("Today, I am
        # proud to work with…") and clause joins ("…; I got to speak…") still match.
        boundary = at_start or left[-1] in ".!?;:," or bool(
            re.search(r"(?:^|\s)(?:and|but|so|then|yet|or|also|plus)$", left))
        if not boundary:
            continue
        # Reject if the current clause OPENS with an irrealis operator (the bare frame
        # is already start-anchored; this protects the anchored/present frames from
        # "In my dreams, I am proud to have founded Beta" laundering through a comma).
        sent = re.split(r"[.!?]", norm_hay[:sm.start()])[-1]
        if _EPI_IRREALIS_RE.search(sent):
            continue
        tail = norm_hay[sm.end():].lstrip()
        if present.match(tail):
            return True
        if not present_only and anchored.match(tail):
            return True
        if at_start and not present_only and bare.match(tail):
            return True
    return False


def _episodic_object(revised, end):
    """Normalized object tail: revised text from the verb span to the next clause
    boundary, e.g. "I work with Acme." -> "acme"."""
    seg = revised[end:]
    stop = re.search(r"[.!?,;:]", seg)
    return _norm(seg[:stop.start()] if stop else seg)


def _episodic_span_supported(verb_surface, obj_norm, norm_hay):
    """One episodic occurrence: plain (object-blind) containment OR a veridical
    frame match (object-aware)."""
    if _contains(norm_hay, verb_surface):
        return True
    parsed = _parse_episodic_claim(verb_surface)
    if parsed is None:
        return False
    subj, lemma, verb_exact, prep = parsed
    return _episodic_frame_supported(subj, lemma, verb_exact, prep, obj_norm, norm_hay)


def _episodic_group_supported(spans, revised, ctx):
    """(in_source, in_facts) for a FIRST_PERSON_EPISODIC group. EVERY occurrence
    must be supported (so a fabricated second occurrence cannot ride a supported
    first one)."""
    in_src = True
    in_fct = bool(ctx["norm_facts"])
    for s, e in spans:
        verb_surface = revised[s:e]
        obj_norm = _episodic_object(revised, e)
        if not _episodic_span_supported(verb_surface, obj_norm, ctx["norm_source"]):
            in_src = False
        if ctx["norm_facts"] and not _episodic_span_supported(verb_surface, obj_norm, ctx["norm_facts"]):
            in_fct = False
    return in_src, in_fct


def _supported(ctype, surface, ctx):
    """Return (in_source, in_facts) for a single claim.

    ``ctx`` carries the precomputed normalized source/facts text, numeric value
    sets, and canonical date sets.
    """
    if ctype in ("NUMBER", "QUANTITY"):
        # Digit values first; if the surface is spelled out ("thirty", "fifty
        # thousand") fall back to the word lexicon so it still compares by VALUE.
        vals = _num_values(surface) or _words_to_numbers(surface)
        if vals:
            in_src = any(v in ctx["source_vals"] for v in vals)
            in_fct = any(v in ctx["facts_vals"] for v in vals)
            return in_src, in_fct
        # Vague word-quantity ("a handful") -> containment fallback below.
    elif ctype == "DATE":
        canon = _canon_date_one(surface)
        in_src = (
            (canon is not None and canon in ctx["source_date_canons"])
            or _contains(ctx["norm_source"], surface)
        )
        in_fct = bool(ctx["norm_facts"]) and (
            (canon is not None and canon in ctx["facts_date_canons"])
            or _contains(ctx["norm_facts"], surface)
        )
        return in_src, in_fct
    in_src = _contains(ctx["norm_source"], surface)
    in_fct = bool(ctx["norm_facts"]) and _contains(ctx["norm_facts"], surface)
    return in_src, in_fct


# --- Public API -------------------------------------------------------------

def claims_diff(source: str, revised: str, facts: dict | None = None) -> dict:
    """Diff factual claims introduced by ``revised`` against ``source``.

    Returns ``{"new_claims": [...], "truth_required": bool}`` where each claim is
    ``{"text", "type", "in_source", "in_facts", "spans"}``. ``truth_required`` is
    True iff at least one claim is unsupported by both ``source`` and ``facts``.
    """
    source = _desmart(source or "")
    revised = _desmart(revised or "")

    facts_text = _desmart("\n".join(_facts_allow(facts)))
    ctx = {
        "norm_source": _norm(source),
        "source_vals": _value_set(source),
        "source_date_canons": _date_canon_set(source),
        "norm_facts": _norm(facts_text),
        "facts_vals": _value_set(facts_text),
        "facts_date_canons": _date_canon_set(facts_text),
    }

    accepted = _resolve_overlaps(_extract_candidates(revised))

    groups: dict = {}
    for c in accepted:
        surface = revised[c["start"]:c["end"]]
        key = (c["type"], _norm(surface))
        g = groups.get(key)
        if g is None:
            g = {"type": c["type"], "spans": []}
            groups[key] = g
        g["spans"].append([c["start"], c["end"]])

    new_claims = []
    for g in groups.values():
        g["spans"].sort()
        first = g["spans"][0]
        text = revised[first[0]:first[1]]
        if g["type"] == "FIRST_PERSON_EPISODIC":
            in_src, in_fct = _episodic_group_supported(g["spans"], revised, ctx)
        else:
            in_src, in_fct = _supported(g["type"], text, ctx)
        new_claims.append({
            "text": text,
            "type": g["type"],
            "in_source": in_src,
            "in_facts": in_fct,
            "spans": g["spans"],
        })

    new_claims.sort(key=lambda c: c["spans"][0])
    truth_required = any(
        (not c["in_source"]) and (not c["in_facts"]) for c in new_claims
    )
    return {"new_claims": new_claims, "truth_required": truth_required}
