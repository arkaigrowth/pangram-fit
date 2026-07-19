"""Command-line entry point for pangram-fit (CONTRACT.md `cli.py`).

``argparse`` dispatch over the V1 subcommands (PLAN.md §5): ``lint``, ``score``,
``segments``, ``claims-diff``, ``step``, ``envcheck``, ``schema-probe``,
``auth-probe``, ``calibrate``, ``eval`` (PLAN §6.5 harness), ``version``.

Wire contract (see ``_envelope.py``): every subcommand emits **exactly one**
JSON object via :func:`emit` and returns an :class:`ExitCode`. A single
``except PangramFitError`` handler maps any typed failure to its documented exit
code; usage/unknown errors map to ``BadUsage`` (exit 2).

Single exception (SHOULD-6): ``--help`` / ``-h`` (including the bare
``pangram-fit --help``) print argparse's human-readable usage text and exit via
``SystemExit``; this is the ONE human-facing path that does NOT emit a JSON
envelope. It is left deliberately un-mangled. Every *other* code path (every
subcommand result AND every usage error) still emits exactly one JSON object.

Key handling: the Pangram API key is read from ``PANGRAM_API_KEY`` first, then
from the macOS Keychain service ``pangram-fit`` as a fallback. There is never a
CLI flag for the key (it would leak into shell/process logs). ``-`` as the text
argument reads stdin via :func:`read_stdin_text`.

Stdlib only. No embedded LLM. The free/offline commands (``lint``,
``claims-diff``, ``envcheck``, ``version``) never touch the network; the paid
commands construct a :class:`PangramClient` lazily so monkeypatching it in unit
tests keeps the whole suite offline.
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import shutil
import socket
import subprocess
import sys
import urllib.parse

from pangram_fit import __version__
from pangram_fit._envelope import (
    AuthError,
    BadUsage,
    ExitCode,
    PangramFitError,
    emit,
    err_envelope,
    ok_envelope,
    read_stdin_text,
)
from pangram_fit.claims_diff import claims_diff
from pangram_fit.eval_harness import (
    DEFAULT_MIN_R,
    DEFAULT_MIN_SUPPORT,
    build_rules_validated,
    correlate_rules,
    decide_gradient_trust,
    rule_densities,
)
from pangram_fit.ledger import Ledger
from pangram_fit.linter import lint
from pangram_fit.pangram_client import DEFAULT_ENDPOINT, PangramClient

# --- small shared helpers ---------------------------------------------------

_KEYCHAIN_SERVICE = "pangram-fit"
_KEYCHAIN_STATUS_NOT_CHECKED = "not_checked"


def _read_keychain_key() -> tuple[str, str]:
    """Return ``(key, status)`` from the macOS Keychain fallback.

    The secret comes back on stdout from ``security ... -w``. Capture it, never
    echo it, never include stderr in envelopes, and avoid ``shell=True``.
    """
    if sys.platform != "darwin":
        return "", "unavailable"

    security_bin = pathlib.Path("/usr/bin/security")
    if not security_bin.exists():
        return "", "unavailable"

    try:
        proc = subprocess.run(
            [
                str(security_bin),
                "find-generic-password",
                "-s",
                _KEYCHAIN_SERVICE,
                "-w",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return "", "error"

    if proc.returncode != 0:
        return "", "missing"

    key = (proc.stdout or "").strip()
    return (key, "found") if key else ("", "error")


def _load_api_key() -> tuple[str, str, str]:
    """Resolve the API key as ``(key, source, keychain_status)``.

    Environment wins deliberately: it is explicit, CI-friendly, and easy for
    agents to override in one command without mutating local credentials.
    """
    key = (os.environ.get("PANGRAM_API_KEY") or "").strip()
    if key:
        return key, "env", _KEYCHAIN_STATUS_NOT_CHECKED

    key, keychain_status = _read_keychain_key()
    if key:
        return key, "keychain", keychain_status

    return "", "missing", keychain_status


def _require_key() -> str:
    """Return the API key from env/Keychain, or raise :class:`AuthError`."""
    key, _source, _keychain_status = _load_api_key()
    if not key:
        raise AuthError(
            "PANGRAM_API_KEY is not set and macOS Keychain service "
            f"{_KEYCHAIN_SERVICE!r} did not provide a key; set the environment "
            "variable or add the Keychain generic password (never pass the key "
            "as a CLI flag)"
        )
    return key


def _make_client() -> PangramClient:
    """Construct a :class:`PangramClient` after confirming a key is present.

    References the module-global ``PangramClient`` so unit tests can monkeypatch
    it to an offline stub.
    """
    endpoint = (os.environ.get("PANGRAM_ENDPOINT") or DEFAULT_ENDPOINT).strip()
    return PangramClient(_require_key(), endpoint=endpoint)


def _coerce_float(value, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _score_mode(result) -> str:
    """Report the score's locality from the ACTUAL response window structure.

    Pangram windowing is coarse: even a 160-word sample comes back as a SINGLE
    window (SCHEMA.md §"Parser notes"), so word count says nothing about whether
    a per-region gradient exists. The honest signal is the number of parsed
    windows: ``<= 1`` window means the result is one global, non-localizable
    score (``"single-window"``); ``> 1`` means it is segmented (``"windowed"``).
    ``localizable`` (emitted alongside) stays the source of truth.
    """
    return "windowed" if len(result.windows) > 1 else "single-window"


def _resolve_text(args) -> str:
    """Resolve the input text for a text-taking command.

    ``--text`` (tiny inline example) wins if given; otherwise the positional
    ``input`` is used: ``-`` reads stdin, any other value is treated as literal
    inline text. With no input argument, piped (non-tty) stdin is auto-read via
    the same path as ``-``; a tty with no argument -> :class:`BadUsage` (never
    block waiting on an interactive terminal).
    """
    inline = getattr(args, "text", None)
    if inline is not None:
        return inline
    src = getattr(args, "input", None)
    if src == "-":
        return read_stdin_text()
    if src is None:
        if not sys.stdin.isatty():
            return read_stdin_text()
        raise BadUsage(
            "no input: pipe text in (auto-detected), pass '-' to read stdin "
            "(primary), or --text for a tiny inline example"
        )
    return src


def _read_text_file(path: str) -> str:
    try:
        return pathlib.Path(path).read_text(encoding="utf-8")
    except OSError as exc:
        raise BadUsage(f"cannot read file {path!r}: {exc}") from exc


def _read_json_file(path: str):
    raw = _read_text_file(path)
    try:
        return json.loads(raw)
    except (ValueError, TypeError) as exc:
        raise BadUsage(f"invalid JSON in {path!r}: {exc}") from exc


def _schema_cache_path() -> pathlib.Path:
    override = os.environ.get("PANGRAM_FIT_CACHE")
    if override:
        return pathlib.Path(override)
    return pathlib.Path.home() / ".cache" / "pangram-fit" / "schema.json"


def _tcp_reachable(host: str, port: int, timeout: float = 3.0) -> bool:
    """Best-effort TCP reachability probe. NOT a paid API call, just a connect.

    Returns False (never raises) when the host is unset or unreachable.
    """
    if not host:
        return False
    try:
        with socket.create_connection((host, int(port)), timeout=timeout):
            return True
    except OSError:
        return False


# --- command handlers -------------------------------------------------------

def _cmd_lint(args) -> int:
    """Free/offline advisory hints. Never a score (red-team FATAL-1)."""
    text = _resolve_text(args)
    config = None
    if getattr(args, "disable", None):
        config = {"disabled": list(args.disable)}
    hints = lint(text, config)
    emit(ok_envelope(
        hints=[h.to_dict() for h in hints],
        note="advisory only; not a score",
    ))
    return int(ExitCode.OK)


def _cmd_score(args) -> int:
    """Paid /v3 score. Raw Pangram fields first; composite only as experimental."""
    text = _resolve_text(args)
    client = _make_client()
    result = client.score(text)
    # SHOULD-9: locality is a property of the RESPONSE, not the input word count.
    # A single coarse window is not localizable however long the text is.
    emit(ok_envelope(
        raw=result.raw,
        experimental_score=result.experimental_score,
        mode=_score_mode(result),
        localizable=len(result.windows) > 1,
        credits=1,
    ))
    return int(ExitCode.OK)


def _cmd_segments(args) -> int:
    """Paid windowed score (+ optional re-scoring to estimate API jitter)."""
    text = _resolve_text(args)
    samples = max(0, int(getattr(args, "samples", 0) or 0))
    client = _make_client()

    result = client.score(text)
    scores = [result.experimental_score]
    for _ in range(samples):
        scores.append(client.score(text).experimental_score)

    windows = result.raw.get("windows", []) if isinstance(result.raw, dict) else []
    offending = [
        w for w in windows
        if isinstance(w, dict) and _coerce_float(w.get("ai_assistance_score")) >= 0.5
    ]
    # Re-scoring measures identical-text API jitter only (FATAL-3), never
    # semantic-equivalent variance.
    noise_band = (max(scores) - min(scores)) if len(scores) > 1 else 0.0

    emit(ok_envelope(
        raw=result.raw,
        windows=windows,
        offending=offending,
        localizable=len(windows) > 1,
        noise_band=noise_band,
        credits=1 + samples,
    ))
    return int(ExitCode.OK)


def _cmd_claims_diff(args) -> int:
    """Generic truth-gate: source=prev, revised=revised. Unsupported -> exit 6."""
    source = _read_text_file(args.prev)
    revised = _read_text_file(args.revised)
    facts = _read_json_file(args.facts) if getattr(args, "facts", None) else None

    result = claims_diff(source, revised, facts)
    # Per PLAN §5 the diff itself is a SUCCESS envelope that *carries*
    # truth_required; the exit code (6) is how the caller learns the step failed.
    emit(ok_envelope(
        new_claims=result["new_claims"],
        truth_required=result["truth_required"],
    ))
    if result["truth_required"]:
        return int(ExitCode.TRUTH_REQUIRED)
    return int(ExitCode.OK)


def _cmd_step(args) -> int:
    """Combine lint + (optional) score + claims_diff + cumulative guardrails.

    Verdict: ``pass`` | ``continue`` | ``stall`` | ``truth_required``. Only
    ``truth_required`` returns the non-zero exit 6; the rest are exit 0 (the
    command succeeded in producing a verdict). Cumulative credit/iter limits are
    enforced only when BOTH ``--run-id`` and ``--ledger`` are given, else they
    are advisory (SHOULD-2).
    """
    text = _resolve_text(args)
    hints = lint(text)

    claims = None
    if getattr(args, "prev", None):
        source = _read_text_file(args.prev)
        facts = _read_json_file(args.facts) if getattr(args, "facts", None) else None
        claims = claims_diff(source, text, facts)

    run_id = getattr(args, "run_id", None)
    ledger_path = getattr(args, "ledger", None)
    advisory = not (run_id and ledger_path)
    max_iters = int(getattr(args, "max_iters", 4) or 4)
    max_credits = getattr(args, "max_credits", None)
    max_credits = int(max_credits) if max_credits is not None else None
    target = getattr(args, "target", None)

    guardrails = {
        "advisory": advisory,
        "max_iters": max_iters,
        "max_credits": max_credits,
    }
    hints_out = [h.to_dict() for h in hints]

    # SHOULD-4: fabrication short-circuits BEFORE any paid work. If the revised
    # text introduces unsupported claims, abort the step *before* constructing a
    # client, calling the scorer, or appending a (paid) ledger record. Truth
    # beats spend. credits == 0 and the scorer is never reached.
    if claims is not None and claims["truth_required"]:
        emit(ok_envelope(
            verdict="truth_required",
            hints=hints_out,
            score=None,
            claims=claims,
            cumulative=None,
            guardrails=guardrails,
            credits=0,
        ))
        return int(ExitCode.TRUTH_REQUIRED)

    # SHOULD-5: when cumulative tracking is active (BOTH --run-id and --ledger),
    # read the PRIOR totals and enforce --max-iters / --max-credits BEFORE any
    # optional paid score call. A run that has already hit a cap stalls without
    # spending another credit.
    ledger = None
    limit_reached = False
    if not advisory:
        ledger = Ledger(ledger_path)
        prior = ledger.totals(run_id)
        limit_reached = prior["iters"] >= max_iters or (
            max_credits is not None and prior["credits"] >= max_credits
        )

    score_block = None
    credits_spent = 0
    if getattr(args, "score", False) and not limit_reached:
        client = _make_client()
        result = client.score(text)
        credits_spent = 1
        score_block = {
            "raw": result.raw,
            "experimental_score": result.experimental_score,
        }

    cumulative = None
    if ledger is not None:
        ledger.append(
            {"run_id": run_id, "kind": "step", "credits": credits_spent},
            text=text,
        )
        cumulative = ledger.totals(run_id)

    if limit_reached:
        verdict = "stall"
    elif (
        score_block is not None
        and target is not None
        and score_block["experimental_score"] <= float(target)
    ):
        verdict = "pass"
    elif cumulative is not None and (
        cumulative["iters"] >= max_iters
        or (max_credits is not None and cumulative["credits"] >= max_credits)
    ):
        verdict = "stall"
    else:
        verdict = "continue"

    emit(ok_envelope(
        verdict=verdict,
        hints=hints_out,
        score=score_block,
        claims=claims,
        cumulative=cumulative,
        guardrails=guardrails,
        credits=credits_spent,
    ))
    return int(ExitCode.OK)


def _cmd_envcheck(args) -> int:
    """Environment report. Makes NO paid API calls (FATAL-2 / Codex sandbox)."""
    key, key_source, keychain_status = _load_api_key()
    endpoint = (os.environ.get("PANGRAM_ENDPOINT") or DEFAULT_ENDPOINT).strip()
    parts = urllib.parse.urlsplit(endpoint)
    host = parts.hostname or ""
    port = parts.port or (443 if parts.scheme == "https" else 80)
    network_reachable = _tcp_reachable(host, port)

    log_dir = pathlib.Path(getattr(args, "log_dir", ".") or ".")
    probe_dir = log_dir if log_dir.exists() else log_dir.parent
    writable = bool(probe_dir) and os.access(str(probe_dir), os.W_OK)

    cache = _schema_cache_path()
    paid_blockers = []
    if not key:
        paid_blockers.append("api_key")
    if not network_reachable:
        paid_blockers.append("network")

    emit(ok_envelope(
        on_path=shutil.which("pangram-fit") is not None,
        key_present=bool(key),
        key_source=key_source,
        keychain_service=_KEYCHAIN_SERVICE,
        keychain_status=keychain_status,
        endpoint=endpoint,
        network_reachable=network_reachable,
        paid_ready=bool(key) and network_reachable,
        paid_blockers=paid_blockers,
        next_action=(
            "paid commands are ready"
            if bool(key) and network_reachable
            else "free commands are available; for paid score/segments, rerun with "
            "Keychain+network access or ask the parent session to run the paid command"
        ),
        writable_log_dir=writable,
        log_dir=str(log_dir),
        schema_cache="present" if cache.exists() else "absent",
        schema_cache_path=str(cache),
        version=__version__,
    ))
    return int(ExitCode.OK)


def _cmd_schema_probe(args) -> int:
    """Validate the live /v3 response shape (1 credit) and cache the result.

    A bad shape surfaces as :class:`SchemaError` from the parser -> exit 5.
    """
    client = _make_client()
    result = client.score("The quick brown fox jumps over the lazy dog.")

    cache = _schema_cache_path()
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(
        json.dumps({
            "endpoint": client.endpoint,
            "version": result.version,
            "required_fields": ["prediction_short", "fraction_ai", "windows"],
            "verified": True,
        }),
        encoding="utf-8",
    )

    emit(ok_envelope(
        verified=True,
        version=result.version,
        endpoint=client.endpoint,
        required_fields=["prediction_short", "fraction_ai", "windows"],
        schema_cache_path=str(cache),
        credits=1,
    ))
    return int(ExitCode.OK)


def _cmd_auth_probe(args) -> int:
    """Confirm the key is valid via a minimal scored call (1 credit).

    HTTP 401 -> :class:`AuthError` -> exit 3. Pangram's /v3 response body does
    not report remaining credits, so that is reported as ``"unknown"``.
    """
    client = _make_client()
    client.score("ok")
    emit(ok_envelope(
        key_valid=True,
        credits_remaining="unknown",
        note="/v3 does not report remaining credits in the response body",
        credits_spent=1,
    ))
    return int(ExitCode.OK)


def _cmd_calibrate(args) -> int:
    """Score the human-text samples in a directory (one paid call per ``*.txt``).

    Requires at least ``--min-n`` samples to emit a target; otherwise reports a
    distribution only with ``target_available=false`` (SHOULD-4).
    """
    samples_dir = pathlib.Path(args.samples_dir)
    if not samples_dir.is_dir():
        raise BadUsage(f"--samples-dir is not a directory: {samples_dir}")

    files = sorted(p for p in samples_dir.glob("*.txt") if p.is_file())
    min_n = int(getattr(args, "min_n", 3) or 3)

    client = _make_client()
    scores = [client.score(p.read_text(encoding="utf-8")).experimental_score for p in files]
    n = len(scores)

    distribution = {
        "n": n,
        "min": (min(scores) if scores else None),
        "max": (max(scores) if scores else None),
        "mean": (sum(scores) / n if scores else None),
    }

    if n < min_n:
        emit(ok_envelope(
            distribution=distribution,
            target=None,
            target_available=False,
            note=f"need >= {min_n} samples for a target; got {n}",
            credits=n,
        ))
        return int(ExitCode.OK)

    emit(ok_envelope(
        distribution=distribution,
        target=distribution["mean"],
        target_available=True,
        credits=n,
    ))
    return int(ExitCode.OK)


def _cmd_eval(args) -> int:
    """Eval harness (PLAN §6.5): correlate per-rule lint density with Pangram
    score across a labeled corpus, then decide which rules earn gradient-trust.

    Costs **one paid credit per ``*.txt`` sample** (the lint pass is free; the
    score is not). Walks ``--corpus-dir`` recursively; a sample's immediate
    parent directory name is recorded as its label (e.g. ``human``/``ai``) for
    the sanity counts. Writes the ``rules_validated.json`` verdict to ``--out``
    (default ``<corpus-dir>/rules_validated.json``) and emits a summary. With no
    corpus this command simply has nothing to score; the harness logic itself
    is unit-tested offline.
    """
    corpus_dir = pathlib.Path(args.corpus_dir)
    if not corpus_dir.is_dir():
        raise BadUsage(f"--corpus-dir is not a directory: {corpus_dir}")

    files = sorted(p for p in corpus_dir.rglob("*.txt") if p.is_file())
    if not files:
        raise BadUsage(
            f"no .txt samples under {corpus_dir}; see eval_corpus/README.md for "
            "the expected layout (human/ and ai/ subdirectories of .txt files)"
        )

    min_r = _coerce_float(getattr(args, "min_r", DEFAULT_MIN_R), DEFAULT_MIN_R)
    min_support = int(getattr(args, "min_support", DEFAULT_MIN_SUPPORT) or DEFAULT_MIN_SUPPORT)

    client = _make_client()
    samples: list = []
    labels: dict = {}
    for path in files:
        text = path.read_text(encoding="utf-8")
        score = client.score(text).experimental_score
        samples.append({"densities": rule_densities(text), "score": score})
        label = path.parent.name if path.parent != corpus_dir else "(root)"
        labels[label] = labels.get(label, 0) + 1

    correlations = correlate_rules(samples)
    decisions = decide_gradient_trust(correlations, min_r=min_r, min_support=min_support)
    payload = build_rules_validated(
        correlations, decisions,
        n=len(samples), min_r=min_r, min_support=min_support, source=str(corpus_dir),
    )

    out_path = pathlib.Path(getattr(args, "out", None) or (corpus_dir / "rules_validated.json"))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    trusted = sorted(r for r, d in decisions.items() if d["gradient_trusted"])
    emit(ok_envelope(
        n=len(samples),
        credits=len(samples),
        labels=labels,
        trusted_rules=trusted,
        rules_validated_path=str(out_path),
        rules=payload["rules"],
    ))
    return int(ExitCode.OK)


def _cmd_version(args) -> int:
    emit(ok_envelope(name="pangram-fit", version=__version__))
    return int(ExitCode.OK)


# --- parser -----------------------------------------------------------------

class _ArgParser(argparse.ArgumentParser):
    """ArgumentParser that raises :class:`BadUsage` instead of calling
    ``sys.exit`` on a parse error, so the CLI emits exactly one JSON error
    envelope and returns exit 2 for every malformed invocation.

    Only ``error()`` is overridden. The built-in ``--help`` / ``-h`` action is
    left untouched on purpose (SHOULD-6): it prints argparse's human-readable
    usage and exits via ``SystemExit``, the single documented exception to the
    one-JSON-object wire contract. Do NOT mangle it into a JSON envelope.
    """

    def error(self, message: str):  # noqa: D401 - argparse hook
        raise BadUsage(message)


def _add_text_input(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "input",
        nargs="?",
        default=None,
        help="'-' to read stdin (primary input), or literal inline text",
    )
    parser.add_argument(
        "--text",
        default=None,
        help="tiny inline example only (leaks to shell/process logs; prefer stdin)",
    )


def _build_parser() -> _ArgParser:
    parser = _ArgParser(
        prog="pangram-fit",
        description="Deterministic AI-detectability scorer + authenticity truth-gate.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("lint", help="advisory style hints (free, offline)")
    _add_text_input(p)
    p.add_argument(
        "--disable", action="append", dest="disable", default=None,
        metavar="RULE", help="disable a lint rule (repeatable)",
    )
    p.set_defaults(func=_cmd_lint)

    p = sub.add_parser("score", help="Pangram /v3 score (paid, 1 credit)")
    _add_text_input(p)
    p.set_defaults(func=_cmd_score)

    p = sub.add_parser("segments", help="windowed score (paid)")
    _add_text_input(p)
    p.add_argument(
        "--samples", type=int, default=0,
        help="extra re-scores to estimate API jitter (each costs 1 credit)",
    )
    p.set_defaults(func=_cmd_segments)

    p = sub.add_parser("claims-diff", help="generic truth-gate diff (offline)")
    p.add_argument("--prev", required=True, help="path to the source/prev text")
    p.add_argument("--revised", required=True, help="path to the revised text")
    p.add_argument("--facts", default=None, help="optional JSON allowlist of facts")
    p.set_defaults(func=_cmd_claims_diff)

    p = sub.add_parser("step", help="combined lint+score+claims verdict")
    _add_text_input(p)
    p.add_argument("--prev", default=None, help="path to source text for claims-diff")
    p.add_argument("--facts", default=None, help="optional JSON allowlist of facts")
    p.add_argument("--run-id", dest="run_id", default=None)
    p.add_argument("--ledger", default=None, help="JSONL ledger path for cumulative limits")
    p.add_argument("--target", type=float, default=None, help="experimental_score pass threshold")
    p.add_argument("--max-iters", dest="max_iters", type=int, default=4)
    p.add_argument("--max-credits", dest="max_credits", type=int, default=None)
    p.add_argument("--score", action="store_true", default=False, help="include a paid Pangram score")
    p.set_defaults(func=_cmd_step)

    p = sub.add_parser("envcheck", help="environment report (no paid calls)")
    p.add_argument("--log-dir", dest="log_dir", default=".")
    p.set_defaults(func=_cmd_envcheck)

    p = sub.add_parser("schema-probe", help="validate live /v3 shape (1 credit)")
    p.set_defaults(func=_cmd_schema_probe)

    p = sub.add_parser("auth-probe", help="check key validity (1 credit)")
    p.set_defaults(func=_cmd_auth_probe)

    p = sub.add_parser("calibrate", help="score human samples in a directory (paid)")
    p.add_argument("--samples-dir", dest="samples_dir", required=True)
    p.add_argument("--min-n", dest="min_n", type=int, default=3)
    p.set_defaults(func=_cmd_calibrate)

    p = sub.add_parser(
        "eval", help="correlate lint rules vs Pangram score over a corpus (paid)"
    )
    p.add_argument("--corpus-dir", dest="corpus_dir", required=True)
    p.add_argument("--out", dest="out", default=None, help="rules_validated.json output path")
    p.add_argument("--min-r", dest="min_r", type=float, default=DEFAULT_MIN_R)
    p.add_argument("--min-support", dest="min_support", type=int, default=DEFAULT_MIN_SUPPORT)
    p.set_defaults(func=_cmd_eval)

    p = sub.add_parser("version", help="print the package version")
    p.set_defaults(func=_cmd_version)

    return parser


# --- entry point ------------------------------------------------------------

def main(argv=None) -> int:
    """Parse ``argv`` and dispatch. Always emits exactly one JSON object.

    Returns the process exit code. A single ``except PangramFitError`` maps any
    typed failure to its documented code; usage and otherwise-unhandled errors
    map to :class:`BadUsage` (exit 2).
    """
    parser = _build_parser()
    try:
        args = parser.parse_args(argv)
    except BadUsage as exc:
        emit(err_envelope(exc.exit_code, str(exc)))
        return int(exc.exit_code)

    handler = getattr(args, "func", None)
    if handler is None:  # defensive: required subparsers should prevent this
        emit(err_envelope(ExitCode.BAD_USAGE, "no subcommand given"))
        return int(ExitCode.BAD_USAGE)

    try:
        return int(handler(args))
    except PangramFitError as exc:
        emit(err_envelope(exc.exit_code, str(exc)))
        return int(exc.exit_code)
    except BrokenPipeError:
        return int(ExitCode.OK)
    except Exception as exc:  # noqa: BLE001 - unknown errors -> BAD_USAGE per contract
        emit(err_envelope(ExitCode.BAD_USAGE, f"{type(exc).__name__}: {exc}"))
        return int(ExitCode.BAD_USAGE)


if __name__ == "__main__":
    raise SystemExit(main())
