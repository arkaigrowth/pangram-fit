"""Offline unit tests for the JSONL ledger.

All tests run without network and write only under pytest's ``tmp_path``. A
fixed clock is injected so timestamps are deterministic.
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone

import pytest

from pangram_fit._envelope import BadUsage
from pangram_fit.ledger import Ledger

FIXED = datetime(2026, 1, 2, 3, 4, 5, tzinfo=timezone.utc)

# sha256("hello") — a known external test vector.
HELLO_SHA256 = "2cf24dba5fb0a30e26e83b2ac5b9e29e1b161e5c1fa7425e73043362938b9824"


def make_ledger(tmp_path):
    return Ledger(tmp_path / "ledger.jsonl", clock=lambda: FIXED)


# --- privacy boundary -------------------------------------------------------

def test_append_without_text_param_stores_hash_and_no_text(tmp_path):
    led = make_ledger(tmp_path)
    entry = led.append({"run_id": "r1", "credits": 1})
    assert "input_sha256" in entry  # always present
    assert "text" not in entry


def test_append_default_stores_hash_not_text(tmp_path):
    led = make_ledger(tmp_path)
    entry = led.append({"run_id": "r1", "credits": 1}, text="hello world")
    assert "text" not in entry
    assert entry["input_sha256"] == hashlib.sha256(b"hello world").hexdigest()


def test_append_log_text_true_stores_text(tmp_path):
    led = make_ledger(tmp_path)
    entry = led.append({"run_id": "r1"}, text="secret bio", log_text=True)
    assert entry["text"] == "secret bio"
    assert entry["input_sha256"] == hashlib.sha256(b"secret bio").hexdigest()


def test_append_log_text_false_stores_hash_not_text(tmp_path):
    led = make_ledger(tmp_path)
    entry = led.append({"run_id": "r1"}, text="private", log_text=False)
    assert "text" not in entry
    assert entry["input_sha256"] == hashlib.sha256(b"private").hexdigest()


def test_log_text_false_strips_text_key_from_record(tmp_path):
    # Privacy hardening: raw text smuggled into the record itself is dropped
    # unless log_text is set. gitignore is NOT the boundary; this default is.
    led = make_ledger(tmp_path)
    entry = led.append({"run_id": "r1", "text": "leaked"}, text="leaked")
    assert "text" not in entry


# --- SHOULD-8: nested raw-text leaks ----------------------------------------

def test_log_text_false_redacts_nested_raw_text(tmp_path):
    # A Pangram result echoes the input under raw["text"]. With log_text=False
    # that copy must NOT survive anywhere in the JSONL line, but non-text
    # metrics (fraction_ai) must be preserved.
    path = tmp_path / "ledger.jsonl"
    led = Ledger(path, clock=lambda: FIXED)
    entry = led.append({"raw": {"text": "private draft", "fraction_ai": 1.0}})
    # Returned entry is scrubbed...
    assert "text" not in entry["raw"]
    assert entry["raw"]["fraction_ai"] == 1.0
    assert "input_sha256" in entry
    # ...and so is the persisted line (substring must be entirely absent).
    line = path.read_text(encoding="utf-8")
    assert "private draft" not in line
    assert '"fraction_ai": 1.0' in line


def test_log_text_false_redacts_window_text_fields(tmp_path):
    # windows[].text fields are nested inside a list and must also be redacted.
    path = tmp_path / "ledger.jsonl"
    led = Ledger(path, clock=lambda: FIXED)
    entry = led.append(
        {
            "raw": {
                "fraction_ai": 0.9,
                "windows": [
                    {"text": "secret window one", "label": "AI"},
                    {"text": "secret window two", "label": "Human"},
                ],
            }
        }
    )
    line = path.read_text(encoding="utf-8")
    assert "secret window one" not in line
    assert "secret window two" not in line
    # Non-text window metrics survive.
    windows = entry["raw"]["windows"]
    assert [w.get("label") for w in windows] == ["AI", "Human"]
    assert all("text" not in w for w in windows)


def test_log_text_false_does_not_mutate_nested_caller_record(tmp_path):
    # Recursive redaction must build a new structure, never scrub the caller's
    # own nested dicts.
    led = make_ledger(tmp_path)
    rec = {"raw": {"text": "private draft", "fraction_ai": 1.0}}
    led.append(rec)
    assert rec == {"raw": {"text": "private draft", "fraction_ai": 1.0}}


def test_log_text_true_preserves_nested_text(tmp_path):
    # Opt-in: with log_text=True the nested text is kept verbatim.
    path = tmp_path / "ledger.jsonl"
    led = Ledger(path, clock=lambda: FIXED)
    entry = led.append(
        {"raw": {"text": "private draft", "fraction_ai": 1.0}}, log_text=True
    )
    assert entry["raw"]["text"] == "private draft"
    line = path.read_text(encoding="utf-8")
    assert "private draft" in line


# --- totals -----------------------------------------------------------------

def test_totals_sums_credits_for_run_id_only(tmp_path):
    led = make_ledger(tmp_path)
    led.append({"run_id": "A", "credits": 1}, text="a")
    led.append({"run_id": "A", "credits": 2}, text="b")
    led.append({"run_id": "B", "credits": 5}, text="c")  # different run_id
    assert led.totals("A") == {"credits": 3, "iters": 2}
    assert led.totals("B") == {"credits": 5, "iters": 1}


def test_totals_unknown_run_id_is_zero(tmp_path):
    led = make_ledger(tmp_path)
    led.append({"run_id": "A", "credits": 1}, text="a")
    assert led.totals("Z") == {"credits": 0, "iters": 0}


# --- JSONL integrity --------------------------------------------------------

def test_file_is_valid_jsonl(tmp_path):
    path = tmp_path / "ledger.jsonl"
    led = Ledger(path, clock=lambda: FIXED)
    led.append({"run_id": "A", "credits": 1}, text="x")
    led.append({"run_id": "A", "credits": 2}, text="y")
    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    for line in lines:
        obj = json.loads(line)  # raises if any line is not valid JSON
        assert isinstance(obj, dict)


def test_append_is_append_only(tmp_path):
    path = tmp_path / "ledger.jsonl"
    led = Ledger(path, clock=lambda: FIXED)
    led.append({"run_id": "A"}, text="x")
    led.append({"run_id": "A"}, text="y")
    led.append({"run_id": "A"}, text="z")
    assert len(path.read_text(encoding="utf-8").splitlines()) == 3


# --- records round-trip -----------------------------------------------------

def test_records_round_trip(tmp_path):
    led = make_ledger(tmp_path)
    e1 = led.append({"run_id": "A", "credits": 1}, text="x")
    e2 = led.append({"run_id": "A", "credits": 2}, text="y")
    assert led.records() == [e1, e2]


def test_records_filtered_by_run_id(tmp_path):
    led = make_ledger(tmp_path)
    led.append({"run_id": "A", "credits": 1}, text="x")
    led.append({"run_id": "B", "credits": 1}, text="y")
    a = led.records("A")
    assert len(a) == 1
    assert a[0]["run_id"] == "A"


def test_records_empty_when_no_file(tmp_path):
    led = Ledger(tmp_path / "nope.jsonl", clock=lambda: FIXED)
    assert led.records() == []
    assert led.totals("A") == {"credits": 0, "iters": 0}


# --- hashing & timestamp ----------------------------------------------------

def test_known_sha256_vector(tmp_path):
    led = make_ledger(tmp_path)
    entry = led.append({"run_id": "A"}, text="hello")
    assert entry["input_sha256"] == HELLO_SHA256


def test_injected_clock_is_used(tmp_path):
    led = make_ledger(tmp_path)
    entry = led.append({"run_id": "A"}, text="x")
    assert entry["ts"] == FIXED.isoformat()


def test_default_clock_produces_parseable_iso(tmp_path):
    led = Ledger(tmp_path / "l.jsonl")  # no clock injected -> fallback
    entry = led.append({"run_id": "A"}, text="x")
    # Must parse as ISO-8601; raises ValueError otherwise.
    datetime.fromisoformat(entry["ts"])


# --- safety -----------------------------------------------------------------

def test_append_does_not_mutate_caller_record(tmp_path):
    led = make_ledger(tmp_path)
    rec = {"run_id": "A", "credits": 1}
    led.append(rec, text="x")
    assert rec == {"run_id": "A", "credits": 1}  # no ts / input_sha256 leaked back


def test_append_rejects_non_dict_record(tmp_path):
    led = make_ledger(tmp_path)
    with pytest.raises(BadUsage):
        led.append("not a dict", text="x")
