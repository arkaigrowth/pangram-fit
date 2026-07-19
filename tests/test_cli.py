"""Offline tests for the CLI dispatch (``pangram_fit.cli``).

Every test drives :func:`pangram_fit.cli.main` directly and runs with NO
network: the paid commands construct a :class:`PangramClient`, which is
monkeypatched to an offline stub. Each invocation must emit exactly ONE JSON
object on stdout (``json.loads`` of the captured output would otherwise fail on
extra data) and return the documented exit code.
"""
from __future__ import annotations

import io
import json

import pytest

from pangram_fit import cli
from pangram_fit._envelope import AuthError, SchemaError
from pangram_fit.pangram_client import parse_response


# --- helpers ----------------------------------------------------------------

def _run(argv, capsys):
    """Run main(argv); return (exit_code, parsed_single_json_object)."""
    code = cli.main(argv)
    out = capsys.readouterr().out
    obj = json.loads(out)  # raises on zero or >1 emitted objects
    return code, obj


def _set_stdin(monkeypatch, text: str) -> None:
    monkeypatch.setattr("sys.stdin", io.StringIO(text))


class _FakeStdin(io.StringIO):
    """StringIO with a controllable ``isatty()`` for stdin auto-detect tests."""

    def __init__(self, text: str, tty: bool) -> None:
        super().__init__(text)
        self._tty = tty

    def isatty(self) -> bool:  # noqa: D401 - stdlib override
        return self._tty


def _set_piped_stdin(monkeypatch, text: str, *, tty: bool) -> None:
    monkeypatch.setattr("sys.stdin", _FakeStdin(text, tty))


# A raw /v3 response shaped per SCHEMA.md, parsed into a PangramResult.
_AI_RAW = {
    "prediction_short": "AI",
    "fraction_ai": 1.0,
    "fraction_ai_assisted": 0.0,
    "fraction_human": 0.0,
    "windows": [
        {
            "text": "blah",
            "label": "AI-Generated",
            "ai_assistance_score": 0.99,
            "confidence": "High",
            "start_index": 0,
            "end_index": 4,
            "word_count": 1,
            "token_length": 1,
        }
    ],
    "version": "3.3.2",
}


class _StubClient:
    """Offline PangramClient stub: returns a fixed parsed result, no network."""

    def __init__(self, *args, **kwargs):
        pass

    def score(self, text):
        return parse_response(dict(_AI_RAW))

    # surface used by schema-probe / auth-probe
    endpoint = "https://text.api.pangram.com/v3"


class _AuthFailClient:
    """Stub whose score() raises AuthError (simulated HTTP 401)."""

    def __init__(self, *args, **kwargs):
        pass

    def score(self, text):
        raise AuthError("Pangram API returned 401 Unauthorized")

    endpoint = "https://text.api.pangram.com/v3"


class _ExplodingClient:
    """Stub whose score() must NEVER be reached.

    Used to prove a code path short-circuits BEFORE spending a paid credit: if
    the CLI calls score(), the AssertionError fails the test loudly.
    """

    def __init__(self, *args, **kwargs):
        pass

    def score(self, text):  # pragma: no cover - reaching this IS the failure
        raise AssertionError("scorer must not be called before spend is allowed")

    endpoint = "https://text.api.pangram.com/v3"


# --- lint (free / offline) --------------------------------------------------

def test_lint_stdin_returns_advisory_envelope(capsys, monkeypatch):
    _set_stdin(monkeypatch, "In today's fast-paced world, we unlock synergy — truly.")
    code, out = _run(["lint", "-"], capsys)

    assert code == 0
    assert out["ok"] is True
    assert out["schema"] == "pangram-fit/1"
    assert out["note"] == "advisory only; not a score"
    assert isinstance(out["hints"], list)
    # No aggregate score key is ever exposed by lint.
    assert "experimental_score" not in out
    # Every hint is advisory-only (gradient untrusted in V1).
    for hint in out["hints"]:
        assert hint["gradient_trusted"] is False


def test_lint_disable_rule_suppresses_that_tell(capsys, monkeypatch):
    _set_stdin(monkeypatch, "Plans — dreams — coffee — books — all of it —")
    code, out = _run(["lint", "-", "--disable", "em_dash_overuse"], capsys)

    assert code == 0
    assert all(h["tell"] != "em_dash_overuse" for h in out["hints"])


def test_lint_makes_no_network_call(capsys, monkeypatch):
    # lint must never construct a client.
    def _boom(*a, **k):
        raise AssertionError("lint must not construct a PangramClient")

    monkeypatch.setattr(cli, "PangramClient", _boom)
    _set_stdin(monkeypatch, "hello there friend")
    code, out = _run(["lint", "-"], capsys)
    assert code == 0
    assert out["ok"] is True


# --- version ----------------------------------------------------------------

def test_version_exits_zero(capsys):
    code, out = _run(["version"], capsys)
    assert code == 0
    assert out["ok"] is True
    assert out["version"]
    assert out["name"] == "pangram-fit"


# --- malformed invocation ---------------------------------------------------

def test_unknown_command_is_bad_usage_exit_2(capsys):
    code, out = _run(["definitely-not-a-command"], capsys)
    assert code == 2
    assert out["ok"] is False
    assert out["error"]["code"] == 2
    assert out["error"]["name"] == "BAD_USAGE"


def test_no_subcommand_is_bad_usage_exit_2(capsys):
    code, out = _run([], capsys)
    assert code == 2
    assert out["ok"] is False
    assert out["error"]["code"] == 2


def test_bad_flag_value_is_bad_usage_exit_2(capsys, monkeypatch):
    _set_stdin(monkeypatch, "text")
    code, out = _run(["segments", "-", "--samples", "not-an-int"], capsys)
    assert code == 2
    assert out["ok"] is False


def test_missing_input_is_bad_usage_exit_2(capsys, monkeypatch):
    # lint with neither '-' nor --text, on an interactive (tty) stdin.
    _set_piped_stdin(monkeypatch, "", tty=True)
    code, out = _run(["lint"], capsys)
    assert code == 2
    assert out["ok"] is False


# --- stdin auto-detect (bare-pipe ergonomics) -------------------------------

def test_bare_pipe_auto_reads_stdin_for_lint(capsys, monkeypatch):
    # Non-tty stdin with NO input arg is auto-detected (same path as '-').
    _set_piped_stdin(
        monkeypatch,
        "In today's fast-paced world, we unlock synergy — truly.",
        tty=False,
    )
    code, out = _run(["lint"], capsys)
    assert code == 0
    assert out["ok"] is True
    assert isinstance(out["hints"], list)


def test_bare_pipe_auto_reads_stdin_for_score(capsys, monkeypatch):
    # Paid command reads the bare pipe too (client stubbed offline).
    monkeypatch.setenv("PANGRAM_API_KEY", "test-key")
    monkeypatch.setattr(cli, "PangramClient", _StubClient)
    _set_piped_stdin(monkeypatch, "some draft text to score", tty=False)
    code, out = _run(["score"], capsys)
    assert code == 0
    assert out["ok"] is True
    assert out["credits"] == 1


def test_tty_stdin_no_arg_is_bad_usage_exit_2(capsys, monkeypatch):
    # A tty with no input arg must NEVER block; it errors immediately.
    _set_piped_stdin(monkeypatch, "", tty=True)
    code, out = _run(["lint"], capsys)
    assert code == 2
    assert out["ok"] is False
    assert out["error"]["code"] == 2


def test_explicit_dash_reads_stdin_even_on_tty(capsys, monkeypatch):
    # Explicit '-' is unchanged: it reads stdin regardless of isatty.
    _set_piped_stdin(monkeypatch, "plain draft text", tty=True)
    code, out = _run(["lint", "-"], capsys)
    assert code == 0
    assert out["ok"] is True


def test_text_flag_wins_and_never_reads_stdin(capsys, monkeypatch):
    # --text wins over stdin and must NOT consult stdin at all.
    def _boom():
        raise AssertionError("stdin must not be read when --text is given")

    monkeypatch.setattr(cli, "read_stdin_text", _boom)
    _set_piped_stdin(monkeypatch, "STDIN TEXT", tty=False)
    code, out = _run(
        ["lint", "--text", "In today's fast-paced world, we unlock synergy."],
        capsys,
    )
    assert code == 0
    assert out["ok"] is True


# --- claims-diff (truth-gate) -----------------------------------------------

def test_claims_diff_unsupported_claim_exit_6(tmp_path, capsys):
    prev = tmp_path / "prev.txt"
    prev.write_text("Our cooperative partners with local growers across the region.")
    revised = tmp_path / "rev.txt"
    revised.write_text("Our cooperative now sources from 11 coffee farms across the region.")

    code, out = _run(
        ["claims-diff", "--prev", str(prev), "--revised", str(revised)], capsys
    )

    assert code == 6
    assert out["ok"] is True  # diff succeeded; exit 6 signals truth_required
    assert out["truth_required"] is True
    assert any("11" in c["text"] for c in out["new_claims"])


def test_claims_diff_supported_rephrase_exit_0(tmp_path, capsys):
    prev = tmp_path / "prev.txt"
    prev.write_text("We roast small batches and ship within two days.")
    revised = tmp_path / "rev.txt"
    revised.write_text("Small batches get roasted and shipped within two days.")

    code, out = _run(
        ["claims-diff", "--prev", str(prev), "--revised", str(revised)], capsys
    )

    assert code == 0
    assert out["truth_required"] is False


def test_claims_diff_facts_allowlist_supports_claim(tmp_path, capsys):
    prev = tmp_path / "prev.txt"
    prev.write_text("Our beans come from family-run cooperatives.")
    revised = tmp_path / "rev.txt"
    revised.write_text("Our beans come from family-run cooperatives in Kenya.")
    facts = tmp_path / "facts.json"
    facts.write_text(json.dumps({"allow": ["Kenya"]}))

    code, out = _run(
        [
            "claims-diff",
            "--prev", str(prev),
            "--revised", str(revised),
            "--facts", str(facts),
        ],
        capsys,
    )

    assert code == 0
    assert out["truth_required"] is False


def test_claims_diff_missing_file_is_bad_usage(tmp_path, capsys):
    revised = tmp_path / "rev.txt"
    revised.write_text("whatever")
    code, out = _run(
        ["claims-diff", "--prev", str(tmp_path / "nope.txt"), "--revised", str(revised)],
        capsys,
    )
    assert code == 2
    assert out["ok"] is False


def test_claims_diff_missing_required_arg_is_bad_usage(capsys):
    code, out = _run(["claims-diff", "--prev", "a.txt"], capsys)  # no --revised
    assert code == 2
    assert out["ok"] is False


# --- score (paid; client monkeypatched offline) -----------------------------

def test_score_returns_raw_and_experimental(capsys, monkeypatch):
    monkeypatch.setenv("PANGRAM_API_KEY", "test-key")
    monkeypatch.setattr(cli, "PangramClient", _StubClient)
    _set_stdin(monkeypatch, "some draft text to score")

    code, out = _run(["score", "-"], capsys)

    assert code == 0
    assert out["ok"] is True
    # Raw Pangram fields are exposed first / untouched.
    assert out["raw"]["prediction_short"] == "AI"
    assert out["raw"]["fraction_ai"] == 1.0
    # Composite lives only under experimental_score.
    assert out["experimental_score"] == pytest.approx(1.0)
    assert out["credits"] == 1


def test_score_auth_error_maps_to_exit_3(capsys, monkeypatch):
    monkeypatch.setenv("PANGRAM_API_KEY", "bad-key")
    monkeypatch.setattr(cli, "PangramClient", _AuthFailClient)
    _set_stdin(monkeypatch, "text")

    code, out = _run(["score", "-"], capsys)

    assert code == 3
    assert out["ok"] is False
    assert out["error"]["code"] == 3
    assert out["error"]["name"] == "AUTH"


def test_score_missing_key_maps_to_exit_3(capsys, monkeypatch):
    monkeypatch.delenv("PANGRAM_API_KEY", raising=False)
    monkeypatch.setattr(cli, "_read_keychain_key", lambda: ("", "missing"))
    _set_stdin(monkeypatch, "text")
    code, out = _run(["score", "-"], capsys)
    assert code == 3
    assert out["ok"] is False
    assert out["error"]["name"] == "AUTH"


def test_score_uses_keychain_fallback_when_env_absent(capsys, monkeypatch):
    seen = {}

    class _KeyCapturingClient:
        endpoint = "https://text.api.pangram.com/v3"

        def __init__(self, key, *args, **kwargs):
            seen["key"] = key

        def score(self, text):
            return parse_response(dict(_AI_RAW))

    monkeypatch.delenv("PANGRAM_API_KEY", raising=False)
    monkeypatch.setattr(cli, "_read_keychain_key", lambda: ("keychain-secret", "found"))
    monkeypatch.setattr(cli, "PangramClient", _KeyCapturingClient)
    _set_stdin(monkeypatch, "text")

    code, out = _run(["score", "-"], capsys)

    assert code == 0
    assert out["ok"] is True
    assert seen["key"] == "keychain-secret"


def test_env_key_wins_over_keychain_fallback(capsys, monkeypatch):
    seen = {}

    class _KeyCapturingClient:
        endpoint = "https://text.api.pangram.com/v3"

        def __init__(self, key, *args, **kwargs):
            seen["key"] = key

        def score(self, text):
            return parse_response(dict(_AI_RAW))

    def _should_not_check_keychain():
        raise AssertionError("env key must short-circuit keychain lookup")

    monkeypatch.setenv("PANGRAM_API_KEY", "env-secret")
    monkeypatch.setattr(cli, "_read_keychain_key", _should_not_check_keychain)
    monkeypatch.setattr(cli, "PangramClient", _KeyCapturingClient)
    _set_stdin(monkeypatch, "text")

    code, out = _run(["score", "-"], capsys)

    assert code == 0
    assert out["ok"] is True
    assert seen["key"] == "env-secret"


def test_score_schema_error_maps_to_exit_5(capsys, monkeypatch):
    class _SchemaFailClient:
        def __init__(self, *a, **k):
            pass

        def score(self, text):
            raise SchemaError("Pangram response missing required field")

    monkeypatch.setenv("PANGRAM_API_KEY", "k")
    monkeypatch.setattr(cli, "PangramClient", _SchemaFailClient)
    _set_stdin(monkeypatch, "text")
    code, out = _run(["score", "-"], capsys)
    assert code == 5
    assert out["error"]["name"] == "UNVERIFIED_SCHEMA"


def test_score_mode_reflects_window_structure_not_word_count(capsys, monkeypatch):
    # SHOULD-9: mode comes from the RESPONSE window structure, not input word
    # count. Per SCHEMA.md even a 160-word sample returns ONE window, so a long
    # input with a single window must NOT be labelled localizable.
    monkeypatch.setenv("PANGRAM_API_KEY", "k")
    monkeypatch.setattr(cli, "PangramClient", _StubClient)  # _AI_RAW has 1 window
    _set_stdin(monkeypatch, "draft text " * 80)  # ~160 words, still one window

    code, out = _run(["score", "-"], capsys)

    assert code == 0
    assert out["mode"] == "single-window"
    assert out["localizable"] is False


def test_score_mode_windowed_when_multiple_windows(capsys, monkeypatch):
    # The inverse: a tiny input that nonetheless came back as TWO windows is
    # localizable -> mode reflects the actual segmentation, not the word count.
    class _TwoWindowClient:
        def __init__(self, *a, **k):
            pass

        def score(self, text):
            raw = dict(_AI_RAW)
            w = dict(_AI_RAW["windows"][0])
            raw["windows"] = [w, dict(w)]
            return parse_response(raw)

        endpoint = "https://text.api.pangram.com/v3"

    monkeypatch.setenv("PANGRAM_API_KEY", "k")
    monkeypatch.setattr(cli, "PangramClient", _TwoWindowClient)
    _set_stdin(monkeypatch, "hi")  # 1 word, but two windows

    code, out = _run(["score", "-"], capsys)

    assert code == 0
    assert out["mode"] == "windowed"
    assert out["localizable"] is True


# --- segments (paid; offline stub) ------------------------------------------

def test_segments_reports_windows_and_credits(capsys, monkeypatch):
    monkeypatch.setenv("PANGRAM_API_KEY", "k")
    monkeypatch.setattr(cli, "PangramClient", _StubClient)
    _set_stdin(monkeypatch, "draft text")

    code, out = _run(["segments", "-"], capsys)

    assert code == 0
    assert out["ok"] is True
    assert isinstance(out["windows"], list) and len(out["windows"]) == 1
    assert out["localizable"] is False  # single coarse window
    assert out["credits"] == 1
    assert out["offending"]  # the lone window scores 0.99 >= 0.5


def test_segments_samples_add_credits(capsys, monkeypatch):
    monkeypatch.setenv("PANGRAM_API_KEY", "k")
    monkeypatch.setattr(cli, "PangramClient", _StubClient)
    _set_stdin(monkeypatch, "draft text")

    code, out = _run(["segments", "-", "--samples", "2"], capsys)
    assert code == 0
    assert out["credits"] == 3  # 1 + 2 re-scores


# --- step (combined verdict) ------------------------------------------------

def test_step_offline_advisory_continue(capsys, monkeypatch):
    # No --prev, no --score, no ledger -> advisory, continue.
    _set_stdin(monkeypatch, "In today's fast-paced world, we unlock synergy and value.")
    code, out = _run(["step", "-"], capsys)

    assert code == 0
    assert out["ok"] is True
    assert out["verdict"] == "continue"
    assert out["guardrails"]["advisory"] is True
    assert out["score"] is None
    assert isinstance(out["hints"], list)
    assert out["credits"] == 0


def test_step_truth_required_exit_6(tmp_path, capsys, monkeypatch):
    prev = tmp_path / "prev.txt"
    prev.write_text("Our cooperative partners with local growers.")
    _set_stdin(monkeypatch, "Our cooperative now sources from 11 coffee farms.")

    code, out = _run(["step", "-", "--prev", str(prev)], capsys)

    assert code == 6
    assert out["verdict"] == "truth_required"
    assert out["claims"]["truth_required"] is True


def test_step_stall_when_iters_reach_max(tmp_path, capsys, monkeypatch):
    from pangram_fit.ledger import Ledger

    ledger_path = tmp_path / "run.jsonl"
    led = Ledger(ledger_path)
    for _ in range(4):  # pre-existing iterations
        led.append({"run_id": "R", "credits": 0}, text="prior")

    _set_stdin(monkeypatch, "another revision attempt")
    code, out = _run(
        [
            "step", "-",
            "--run-id", "R",
            "--ledger", str(ledger_path),
            "--max-iters", "4",
        ],
        capsys,
    )

    assert code == 0
    assert out["verdict"] == "stall"  # appended -> 5 iters >= max 4
    assert out["guardrails"]["advisory"] is False
    assert out["cumulative"]["iters"] == 5


def test_step_score_pass_under_target(capsys, monkeypatch):
    class _HumanClient:
        def __init__(self, *a, **k):
            pass

        def score(self, text):
            return parse_response({
                "prediction_short": "Human",
                "fraction_ai": 0.0,
                "fraction_ai_assisted": 0.0,
                "fraction_human": 1.0,
                "windows": [],
                "version": "3.3.2",
            })

    monkeypatch.setenv("PANGRAM_API_KEY", "k")
    monkeypatch.setattr(cli, "PangramClient", _HumanClient)
    _set_stdin(monkeypatch, "a genuinely terse human note")

    code, out = _run(["step", "-", "--score", "--target", "0.3"], capsys)

    assert code == 0
    assert out["verdict"] == "pass"
    assert out["score"]["experimental_score"] == pytest.approx(0.0)
    assert out["credits"] == 1


def test_step_truth_required_short_circuits_before_scoring(tmp_path, capsys, monkeypatch):
    # SHOULD-4: claims_diff runs FIRST. An unsupported claim must abort the step
    # before the (monkeypatched) scorer is ever called and before any credit is
    # spent. Repro: source "I like train stations." -> revised "I visited Tokyo
    # and met the mayor." invokes Tokyo (proper noun) + "I visited" (episodic).
    prev = tmp_path / "prev.txt"
    prev.write_text("I like train stations.")
    monkeypatch.setenv("PANGRAM_API_KEY", "k")
    monkeypatch.setattr(cli, "PangramClient", _ExplodingClient)
    _set_stdin(monkeypatch, "I visited Tokyo and met the mayor.")

    code, out = _run(["step", "-", "--prev", str(prev), "--score"], capsys)

    assert code == 6
    assert out["verdict"] == "truth_required"
    assert out["claims"]["truth_required"] is True
    # Scorer never ran -> no score block, zero credits spent.
    assert out["score"] is None
    assert out["credits"] == 0


def test_step_guardrails_block_scoring_when_over_budget(tmp_path, capsys, monkeypatch):
    # SHOULD-5: with --run-id and --ledger, cumulative caps are enforced BEFORE
    # any paid score call. A ledger pre-seeded to credits=5 with --max-credits 4
    # must stall WITHOUT calling the scorer.
    from pangram_fit.ledger import Ledger

    ledger_path = tmp_path / "run.jsonl"
    Ledger(ledger_path).append({"run_id": "R", "credits": 5}, text="prior")

    monkeypatch.setenv("PANGRAM_API_KEY", "k")
    monkeypatch.setattr(cli, "PangramClient", _ExplodingClient)
    _set_stdin(monkeypatch, "another revision attempt")

    code, out = _run(
        [
            "step", "-",
            "--score",
            "--run-id", "R",
            "--ledger", str(ledger_path),
            "--max-credits", "4",
        ],
        capsys,
    )

    assert code == 0
    assert out["verdict"] == "stall"
    # Scorer never ran (over budget) -> no score block, zero credits this step.
    assert out["score"] is None
    assert out["credits"] == 0
    assert out["guardrails"]["advisory"] is False
    # Cumulative credits unchanged by this step (no paid spend).
    assert out["cumulative"]["credits"] == 5


# --- envcheck (no paid calls) -----------------------------------------------

def test_envcheck_reports_environment_without_paid_call(capsys, monkeypatch):
    def _boom(*a, **k):
        raise AssertionError("envcheck must not construct a PangramClient")

    def _should_not_check_keychain():
        raise AssertionError("env key must short-circuit keychain lookup")

    monkeypatch.setattr(cli, "PangramClient", _boom)
    monkeypatch.setattr(cli, "_tcp_reachable", lambda host, port: True)
    monkeypatch.setenv("PANGRAM_API_KEY", "present")
    monkeypatch.setattr(cli, "_read_keychain_key", _should_not_check_keychain)

    code, out = _run(["envcheck"], capsys)

    assert code == 0
    assert out["ok"] is True
    assert out["key_present"] is True
    assert out["key_source"] == "env"
    assert out["keychain_status"] == "not_checked"
    assert out["network_reachable"] is True
    assert out["paid_ready"] is True
    assert out["paid_blockers"] == []
    assert out["next_action"] == "paid commands are ready"
    assert "writable_log_dir" in out
    assert out["schema_cache"] in ("present", "absent")
    assert out["version"]


def test_envcheck_key_absent(capsys, monkeypatch):
    monkeypatch.delenv("PANGRAM_API_KEY", raising=False)
    monkeypatch.setattr(cli, "_read_keychain_key", lambda: ("", "missing"))
    monkeypatch.setattr(cli, "_tcp_reachable", lambda host, port: False)
    code, out = _run(["envcheck"], capsys)
    assert code == 0
    assert out["key_present"] is False
    assert out["key_source"] == "missing"
    assert out["keychain_status"] == "missing"
    assert out["paid_ready"] is False
    assert out["paid_blockers"] == ["api_key", "network"]
    assert "ask the parent session" in out["next_action"]


def test_envcheck_reports_keychain_fallback_without_secret_leak(capsys, monkeypatch):
    monkeypatch.delenv("PANGRAM_API_KEY", raising=False)
    monkeypatch.setattr(cli, "_read_keychain_key", lambda: ("super-secret-value", "found"))
    monkeypatch.setattr(cli, "_tcp_reachable", lambda host, port: False)

    code = cli.main(["envcheck"])
    raw = capsys.readouterr().out
    out = json.loads(raw)

    assert code == 0
    assert out["key_present"] is True
    assert out["key_source"] == "keychain"
    assert out["keychain_service"] == "pangram-fit"
    assert out["keychain_status"] == "found"
    assert out["paid_ready"] is False
    assert out["paid_blockers"] == ["network"]
    assert "super-secret-value" not in raw


# --- single-emit guard ------------------------------------------------------

@pytest.mark.parametrize(
    "argv,stdin",
    [
        (["version"], None),
        (["lint", "-"], "some — text — here"),
        (["bogus"], None),
        (["lint"], None),
    ],
)
def test_each_invocation_emits_exactly_one_json_object(argv, stdin, capsys, monkeypatch):
    if stdin is not None:
        _set_stdin(monkeypatch, stdin)
    cli.main(argv)
    out = capsys.readouterr().out.strip()
    # Exactly one line, and it is a single JSON object.
    assert out.count("\n") == 0
    obj = json.loads(out)
    assert isinstance(obj, dict)
    assert obj["schema"] == "pangram-fit/1"


# --- --help is the single human-facing exception (SHOULD-6) -----------------

def test_normal_subcommands_emit_exactly_one_json_object(capsys, monkeypatch):
    # SHOULD-6: every path OTHER than --help emits exactly one JSON envelope —
    # including the paid commands and usage errors.
    monkeypatch.setenv("PANGRAM_API_KEY", "k")
    monkeypatch.setattr(cli, "PangramClient", _StubClient)
    monkeypatch.setattr(cli, "_tcp_reachable", lambda host, port: False)

    cases = [
        (["version"], None),
        (["lint", "-"], "some — text — here"),
        (["score", "-"], "draft text"),
        (["segments", "-"], "draft text"),
        (["envcheck"], None),
        (["definitely-not-a-command"], None),  # usage error is still one object
    ]
    for argv, stdin in cases:
        if stdin is not None:
            _set_stdin(monkeypatch, stdin)
        cli.main(argv)
        out = capsys.readouterr().out.strip()
        assert out.count("\n") == 0, f"{argv} emitted more than one line"
        obj = json.loads(out)  # raises on zero or >1 emitted objects
        assert isinstance(obj, dict)
        assert obj["schema"] == "pangram-fit/1"


def test_help_is_the_human_facing_exception_not_json(capsys):
    # SHOULD-6: --help prints argparse's human-readable usage and exits via
    # SystemExit. It is intentionally NOT a JSON envelope (the one exception),
    # and must NOT be mangled into one.
    with pytest.raises(SystemExit):
        cli.main(["--help"])
    out = capsys.readouterr().out
    assert "usage:" in out.lower()
    with pytest.raises(json.JSONDecodeError):
        json.loads(out)
