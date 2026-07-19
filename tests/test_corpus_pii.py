"""Deterministic PII linter over the BUILT personal corpus.

Stronger guarantee than ad-hoc grep sweeps: runs with the suite, fails loudly
if a rebuild ever reintroduces phones, quote residue, or (in name-redacted
files) third-party names from the redaction table.

Skips cleanly when personal_corpus/ is absent (fresh checkouts, CI) — the
corpus is git-ignored and machine-local by design.
"""

import json
import re
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
BASE = REPO / "personal_corpus"
MANIFEST = BASE / "manifest.jsonl"

pytestmark = pytest.mark.skipif(
    not MANIFEST.exists(), reason="personal corpus not built on this machine"
)

PHONE = re.compile(r"\(?\b\d{3}\)?[ .-]\d{3}[ .-]\d{4}\b")  # separator required:
# bare 10-digit runs can be order numbers; formatted numbers are the leak shape
QUOTE_RESIDUE = re.compile(
    r"wrote:\s*$|^Begin forwarded message:|^-{4,} ?Forwarded message|^Sent from my ",
    re.M,
)


def _manifest():
    with open(MANIFEST) as f:
        return [json.loads(l) for l in f if l.strip()]


def _text(m):
    return (BASE / m["register"] / (m["id"] + ".txt")).read_text()


def test_every_manifest_entry_has_a_file():
    missing = [m["id"] for m in _manifest()
               if not (BASE / m["register"] / (m["id"] + ".txt")).exists()]
    assert not missing, f"manifest entries without files: {missing[:5]}"


def test_no_formatted_phone_numbers_in_email_registers():
    offenders = [m["id"] for m in _manifest()
                 if m["register"].startswith("email") and PHONE.search(_text(m))]
    assert not offenders, f"phone-shaped strings survived redaction: {offenders[:5]}"


def test_no_quote_or_forward_residue():
    offenders = [m["id"] for m in _manifest() if QUOTE_RESIDUE.search(_text(m))]
    assert not offenders, f"quote/forward residue in: {offenders[:5]}"


def test_name_redacted_files_clean_of_table_names():
    table = BASE / "staging" / "redaction_names.json"
    if not table.exists():
        pytest.skip("redaction table absent")
    names = json.loads(table.read_text())
    pat = re.compile(r"\b(" + "|".join(re.escape(n) for n in names) + r")\b")
    offenders = [m["id"] for m in _manifest()
                 if m.get("name_redacted") and pat.search(_text(m))]
    assert not offenders, f"table names survived in: {offenders[:5]}"


def test_no_empty_corpus_files():
    empty = [m["id"] for m in _manifest() if not _text(m).strip()]
    assert not empty, f"empty corpus files: {empty[:5]}"
