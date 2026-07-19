"""Append-only JSONL ledger for humanizer runs.

Privacy boundary (red-team SHOULD-6): each entry stores an ``input_sha256``
digest of the input plus whatever metrics the caller supplies. The raw input
``text`` is persisted ONLY when ``log_text=True`` is passed explicitly. This
default (not ``.gitignore``) is the privacy boundary.

The default strip is RECURSIVE (red-team SHOULD-8): callers commonly append a
Pangram result whose ``raw`` dict echoes the input under ``raw["text"]`` (and
``raw["windows"][i]["text"]``). With ``log_text=False`` every text-bearing key
is removed at any nesting depth, while non-text metrics survive.

Zero runtime dependencies (stdlib only). Shared exceptions are imported from
``pangram_fit._envelope`` and never redefined here.
"""
from __future__ import annotations

import hashlib
import json
import pathlib
from datetime import datetime, timezone
from typing import Any, Callable, Optional

from pangram_fit._envelope import BadUsage

__all__ = ["Ledger"]

# Keys that carry raw input/output text and must NOT persist when
# ``log_text=False``. A Pangram result echoes the input under ``raw["text"]``
# and each window/segment under ``raw["windows"][i]["text"]``, all sharing the
# same key name, so a single key set covers every nesting depth.
# V1-scope assumption: ``{"text"}`` is the complete set of text-bearing keys,
# verified against every /v3 fixture. If a future schema adds a differently
# named raw-text field, add it here; redaction is key-name driven, so an
# unlisted key would silently persist under ``log_text=False``.
_TEXT_BEARING_KEYS = frozenset({"text"})


def _sha256_text(text: str) -> str:
    """sha256 hex digest of ``text`` encoded as UTF-8."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _sha256_record(record: dict) -> str:
    """Stable content hash of a record, used when no raw ``text`` is supplied.

    Hashing is one-way, so this never leaks raw content even if ``record``
    happens to carry a ``text`` key.
    """
    canonical = json.dumps(record, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _redact_text(value: Any) -> Any:
    """Return a deep copy of ``value`` with every text-bearing key removed.

    Recurses through nested dicts and lists so raw input echoed under deep
    keys (e.g. ``raw["text"]`` or ``raw["windows"][i]["text"]`` produced by a
    Pangram result) cannot persist when ``log_text=False`` (red-team
    SHOULD-8). Non-text metrics (``fraction_ai``, ``label``, scores, ...) are
    preserved. Because a new structure is built, the caller's record (and its
    nested objects) is never mutated.
    """
    if isinstance(value, dict):
        return {
            key: _redact_text(val)
            for key, val in value.items()
            if key not in _TEXT_BEARING_KEYS
        }
    if isinstance(value, (list, tuple)):
        return [_redact_text(item) for item in value]
    return value


def _default_clock() -> datetime:
    """Wall-clock fallback used when no clock is injected."""
    return datetime.now(timezone.utc)


class Ledger:
    """Append-only JSONL audit log: one JSON object per line.

    The optional ``clock`` callable is injected so tests are deterministic; it
    must return a :class:`datetime`. When omitted it falls back to
    ``datetime.now(timezone.utc)``.
    """

    def __init__(
        self,
        path: str | pathlib.Path,
        *,
        clock: Optional[Callable[[], datetime]] = None,
    ) -> None:
        self.path = pathlib.Path(path)
        self._clock: Callable[[], datetime] = clock if clock is not None else _default_clock

    def append(
        self,
        record: dict,
        *,
        text: str | None = None,
        log_text: bool = False,
    ) -> dict:
        """Append ``record`` as one JSONL line; return the stored entry.

        Always stamps ``input_sha256`` (of ``text`` when given, else a content
        hash of the record) and an ISO-8601 ``ts``. Persists the raw ``text``
        field ONLY when ``log_text=True``. The caller's ``record`` is never
        mutated.
        """
        if not isinstance(record, dict):
            raise BadUsage("Ledger.append requires `record` to be a dict")

        entry: dict[str, Any] = dict(record)

        # --- input hash (always present) -----------------------------------
        if text is not None:
            entry["input_sha256"] = _sha256_text(text)
        else:
            entry.setdefault("input_sha256", _sha256_record(record))

        # --- privacy boundary ----------------------------------------------
        if log_text:
            if text is not None:
                entry["text"] = text
            # else: preserve any caller-supplied text (top-level and nested).
        else:
            # Never persist raw text by default. Strip text-bearing keys
            # RECURSIVELY (SHOULD-8): a Pangram result echoes the input under
            # ``raw["text"]`` and ``raw["windows"][i]["text"]``, so a top-level
            # pop alone would leak the input copy. ``input_sha256`` (already
            # set above) is not a text-bearing key and is preserved.
            entry = _redact_text(entry)

        # --- deterministic, injectable timestamp ---------------------------
        entry["ts"] = self._clock().isoformat()

        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
        return entry

    def totals(self, run_id: str) -> dict:
        """Sum ``credits`` and count records for ``run_id`` only.

        Records belonging to other run ids are ignored.
        """
        credits = 0
        iters = 0
        for rec in self.records(run_id):
            iters += 1
            value = rec.get("credits", 0)
            if isinstance(value, bool):
                value = int(value)
            if isinstance(value, (int, float)):
                credits += int(value)
        return {"credits": credits, "iters": iters}

    def records(self, run_id: str | None = None) -> list[dict]:
        """Return all records, or only those whose ``run_id`` matches.

        Missing or empty file yields ``[]``. Blank lines are skipped.
        """
        if not self.path.exists():
            return []
        out: list[dict] = []
        with self.path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                if run_id is None or rec.get("run_id") == run_id:
                    out.append(rec)
        return out
