"""Shared output envelope, exit codes, and exception hierarchy.

This is the single source of truth for the CLI wire contract. Every subcommand
emits exactly ONE JSON object on stdout (via ``emit``) and returns an
``ExitCode``. Keep this module dependency-free (stdlib only); every other
module and every parallel build agent imports from here, so it must not drift.
"""
from __future__ import annotations

import json
import sys
from enum import IntEnum

SCHEMA = "pangram-fit/1"


class ExitCode(IntEnum):
    """Documented process exit codes (see PLAN.md §5)."""

    OK = 0
    BAD_USAGE = 2
    AUTH = 3              # 401 / insufficient credits
    TRANSPORT = 4         # network failure / 5xx / timeout
    UNVERIFIED_SCHEMA = 5  # live response missing required fields
    TRUTH_REQUIRED = 6     # claims_diff found unsupported new claims


# --- Exception hierarchy ----------------------------------------------------
# Every raised error carries the exit code the CLI should return, so cli.py can
# map any failure with a single ``except PangramFitError`` handler.

class PangramFitError(Exception):
    exit_code: ExitCode = ExitCode.TRANSPORT


class BadUsage(PangramFitError):
    exit_code = ExitCode.BAD_USAGE


class AuthError(PangramFitError):
    exit_code = ExitCode.AUTH


class TransportError(PangramFitError):
    exit_code = ExitCode.TRANSPORT


class SchemaError(PangramFitError):
    exit_code = ExitCode.UNVERIFIED_SCHEMA


class TruthRequired(PangramFitError):
    exit_code = ExitCode.TRUTH_REQUIRED


# --- Envelope helpers -------------------------------------------------------

def ok_envelope(**fields) -> dict:
    """Build a success envelope: ``{"schema": ..., "ok": true, **fields}``."""
    env = {"schema": SCHEMA, "ok": True}
    env.update(fields)
    return env


def err_envelope(code: ExitCode, message: str, **fields) -> dict:
    """Build a failure envelope with a structured ``error`` block."""
    env = {
        "schema": SCHEMA,
        "ok": False,
        "error": {"code": int(code), "name": ExitCode(code).name, "message": message},
    }
    env.update(fields)
    return env


def emit(obj: dict, stream=None) -> None:
    """Write exactly one JSON object + trailing newline to stdout (or ``stream``)."""
    out = sys.stdout if stream is None else stream
    json.dump(obj, out, ensure_ascii=False)
    out.write("\n")
    out.flush()


def read_stdin_text() -> str:
    """Primary input path (``-`` argument). Read all of stdin as UTF-8.

    Agents may pass either raw text or a JSON request object ``{"text": "..."}``.
    If stdin parses as a JSON object with a string ``text`` key, that value is
    returned; otherwise the raw stdin content is returned verbatim.
    """
    data = sys.stdin.read()
    stripped = data.strip()
    if stripped.startswith("{"):
        try:
            obj = json.loads(stripped)
        except (ValueError, TypeError):
            return data
        if isinstance(obj, dict) and isinstance(obj.get("text"), str):
            return obj["text"]
    return data
