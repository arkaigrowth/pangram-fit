from __future__ import annotations

"""Pangram /v3 client + tolerant response parser.

Stdlib only (``urllib``). The raw HTTP POST lives in :meth:`PangramClient._post_json`
so unit tests can monkeypatch it without touching the network. The parser is
deliberately tolerant: it requires only the three fields the rest of the package
depends on (``prediction_short``, ``fraction_ai``, ``windows``), defaults missing
optional fractions to ``0.0``, and ignores unknown keys / version drift.

Schema source of truth: ``SCHEMA.md`` + ``tests/fixtures/probe_*.json``.
"""

import json
import re
import urllib.error
import urllib.request
from dataclasses import dataclass, field

from pangram_fit._envelope import AuthError, SchemaError, TransportError

__all__ = [
    "Window",
    "PangramResult",
    "parse_response",
    "PangramClient",
]

DEFAULT_ENDPOINT = "https://text.api.pangram.com/v3"


# --- value coercion helpers -------------------------------------------------

def _as_float(value: object, default: float = 0.0) -> float:
    """Best-effort float coercion; falls back to ``default`` for missing/bad values."""
    if value is None:
        return default
    try:
        return float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return default


def _as_int(value: object, default: int = 0) -> int:
    """Best-effort int coercion; tolerates float-encoded ints and bad values."""
    if value is None:
        return default
    try:
        return int(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        try:
            return int(float(value))  # type: ignore[arg-type]
        except (TypeError, ValueError):
            return default


def _require_float(data: dict, key: str) -> float:
    """Coerce a *required* numeric field; raise ``SchemaError`` if uncoercible."""
    try:
        return float(data[key])
    except (TypeError, ValueError) as exc:
        raise SchemaError(
            f"Pangram response field {key!r} is not a number: {data[key]!r}"
        ) from exc


def _check_fraction(key: str, value: float) -> float:
    """Range-gate a fraction to ``[0.0, 1.0]``.

    A fraction outside the unit interval is an impossible/malformed response
    (it would, e.g., let ``experimental_score`` exceed 1.0), so raise
    ``SchemaError`` rather than propagating the bad value.
    """
    if not (0.0 <= value <= 1.0):
        raise SchemaError(
            f"Pangram response field {key!r} fraction out of range [0.0, 1.0]: {value!r}"
        )
    return value


# Known verdict label variants, normalized (lowercased, hyphens/underscores ->
# space, whitespace squeezed) to their canonical "AI"/"Human" form.
_AI_LABELS = frozenset({"ai", "ai generated"})
_HUMAN_LABELS = frozenset({"human", "human written", "human generated"})
_MIXED_LABELS = frozenset({"mixed", "mixed ai and human", "ai assisted", "ai-assisted"})


def _normalize_prediction_short(value: object) -> str:
    """Map a Pangram ``prediction_short`` verdict to canonical ``"AI"``/``"Human"``.

    Tolerates known label drift: case, surrounding whitespace, and space/hyphen
    variants (e.g. ``"AI Generated"`` / ``"ai-generated"`` -> ``"AI"``). The
    verified real-data values ``"AI"`` and ``"Human"`` pass through unchanged. An
    entirely unknown token raises :class:`SchemaError` instead of being silently
    misclassified as Human.
    """
    raw = str(value)
    token = re.sub(r"[\s\-_]+", " ", raw.strip().lower()).strip()
    if token in _AI_LABELS:
        return "AI"
    if token in _HUMAN_LABELS:
        return "Human"
    if token in _MIXED_LABELS:
        return "Mixed"
    raise SchemaError(
        f"Pangram response field 'prediction_short' has unknown verdict: {raw!r}"
    )


# --- dataclasses ------------------------------------------------------------

@dataclass(frozen=True)
class Window:
    """A single Pangram segment window. Windowing is coarse (see SCHEMA.md)."""

    text: str
    label: str
    ai_assistance_score: float
    confidence: str
    start_index: int
    end_index: int
    word_count: int
    token_length: int


@dataclass(frozen=True)
class PangramResult:
    """Parsed, normalized view over a raw Pangram /v3 response.

    ``raw`` keeps the untouched response dict so callers can read fields this
    parser does not model (per CLI contract: expose RAW fields first).
    """

    raw: dict
    prediction_short: str
    fraction_ai: float
    fraction_ai_assisted: float
    fraction_human: float
    windows: list = field(default_factory=list)
    version: "str | None" = None

    @property
    def is_ai(self) -> bool:
        """True when Pangram's scalar verdict is ``"AI"`` (case-insensitive)."""
        return self.prediction_short.strip().lower() == "ai"

    @property
    def experimental_score(self) -> float:
        """Composite acceptance scalar: ``fraction_ai + 0.5 * fraction_ai_assisted``.

        Per PLAN/SCHEMA: a composite only, never substituted for the raw fields.
        """
        return self.fraction_ai + 0.5 * self.fraction_ai_assisted


# --- parser -----------------------------------------------------------------

def _window_from_dict(item: dict) -> Window:
    """Build a :class:`Window` tolerantly; absent sub-fields get safe defaults."""
    return Window(
        text=str(item.get("text", "")),
        label=str(item.get("label", "")),
        ai_assistance_score=_as_float(item.get("ai_assistance_score"), 0.0),
        confidence=str(item.get("confidence", "")),
        start_index=_as_int(item.get("start_index"), 0),
        end_index=_as_int(item.get("end_index"), 0),
        word_count=_as_int(item.get("word_count"), 0),
        token_length=_as_int(item.get("token_length"), 0),
    )


def parse_response(data: dict) -> PangramResult:
    """Parse a raw Pangram /v3 response dict into a :class:`PangramResult`.

    Required fields: ``prediction_short``, ``fraction_ai``, ``windows``. A missing
    required field raises :class:`SchemaError`. Missing optional fractions
    (``fraction_ai_assisted``, ``fraction_human``) default to ``0.0``. Unknown
    keys and version drift are tolerated.

    ``prediction_short`` is normalized to canonical ``"AI"``/``"Human"`` (tolerating
    label drift like ``"AI Generated"``); an unknown verdict raises
    :class:`SchemaError`. Every fraction is range-gated to ``[0.0, 1.0]``; an
    out-of-range fraction is treated as a malformed response and raises
    :class:`SchemaError`.
    """
    if not isinstance(data, dict):
        raise SchemaError(
            f"Pangram response must be a JSON object, got {type(data).__name__}"
        )

    for key in ("prediction_short", "fraction_ai", "windows"):
        if key not in data:
            raise SchemaError(f"Pangram response missing required field: {key!r}")

    raw_windows = data["windows"]
    if not isinstance(raw_windows, list):
        raise SchemaError(
            f"Pangram response field 'windows' must be a list, "
            f"got {type(raw_windows).__name__}"
        )
    windows = [_window_from_dict(w) for w in raw_windows if isinstance(w, dict)]

    version = data.get("version")
    return PangramResult(
        raw=data,
        prediction_short=_normalize_prediction_short(data["prediction_short"]),
        fraction_ai=_check_fraction("fraction_ai", _require_float(data, "fraction_ai")),
        fraction_ai_assisted=_check_fraction(
            "fraction_ai_assisted", _as_float(data.get("fraction_ai_assisted"), 0.0)
        ),
        fraction_human=_check_fraction(
            "fraction_human", _as_float(data.get("fraction_human"), 0.0)
        ),
        windows=windows,
        version=(str(version) if version is not None else None),
    )


# --- client -----------------------------------------------------------------

class PangramClient:
    """Thin /v3 client. The only network surface is :meth:`_post_json`."""

    def __init__(
        self,
        api_key: str,
        *,
        endpoint: str = DEFAULT_ENDPOINT,
        timeout: float = 45.0,
    ) -> None:
        self.api_key = api_key
        self.endpoint = endpoint
        self.timeout = timeout

    def _post_json(self, payload: dict) -> dict:
        """Raw HTTP POST of ``payload`` as JSON; returns the decoded JSON dict.

        This method does NO error translation; it is the network seam. Tests
        monkeypatch it to return a fixture dict or to raise a simulated error.
        ``urllib`` errors propagate unchanged for :meth:`score` to map.
        """
        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            self.endpoint,
            data=body,
            method="POST",
            headers={
                "Content-Type": "application/json",
                "Accept": "application/json",
                "x-api-key": self.api_key,
            },
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            charset = resp.headers.get_content_charset() or "utf-8"
            return json.loads(resp.read().decode(charset))

    def score(self, text: str) -> PangramResult:
        """Score ``text`` for AI-detectability.

        POSTs ``{"text": text}`` with header ``x-api-key`` and parses the result.
        Error mapping: HTTP 401 (unauthorized) and 402 (payment required /
        insufficient credits) -> :class:`AuthError` (same auth/credit family,
        exit 3); network failure / timeout / 429 / 5xx (and other HTTP errors)
        -> :class:`TransportError`; unparseable shape -> :class:`SchemaError`.
        """
        try:
            data = self._post_json({"text": text})
        except urllib.error.HTTPError as exc:
            if exc.code in (401, 402):
                # 401 unauthorized / 402 payment-required (insufficient credits):
                # both are auth/credit failures the caller must resolve -> exit 3.
                raise AuthError(
                    f"Pangram API auth/credit failure (HTTP {exc.code})"
                ) from exc
            raise TransportError(
                f"Pangram API HTTP error {exc.code}"
            ) from exc
        except urllib.error.URLError as exc:
            raise TransportError(
                f"Pangram API network error: {getattr(exc, 'reason', exc)}"
            ) from exc
        except (TimeoutError, OSError) as exc:
            raise TransportError(f"Pangram API transport failure: {exc}") from exc
        except (ValueError, TypeError) as exc:
            # JSON decode failure on the response body.
            raise SchemaError("Pangram API returned a non-JSON body") from exc

        if not isinstance(data, dict):
            raise SchemaError(
                f"Pangram API returned non-object JSON: {type(data).__name__}"
            )
        return parse_response(data)
