#!/usr/bin/env python3
"""Rebuild personal_corpus/<register>/ files + manifest from staging verdicts.

Deterministic and idempotent: staging candidates + verdict files are the
source of truth; register dirs are wiped and rewritten each run.

Redaction (rubric v2): script-only, never prose edits.
- All email registers: phone numbers -> [phone].
- redact:true keeps additionally: email addresses -> [email], bare 10-11
  digit numbers -> [phone], and third-party person names (from the
  git-ignored staging/redaction_names.json table) -> [name].

Usage: python3 scripts/build_corpus.py
"""

import collections
import json
import re
import shutil
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
BASE = REPO / "personal_corpus"
STAG = BASE / "staging"

PHONE = re.compile(r"\(?\b\d{3}\)?[ .-]?\d{3}[ .-]?\d{4}\b")
BARE_LONG_NUM = re.compile(r"\b\d{10,11}\b")
EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")
STREET = re.compile(
    r"\b\d{2,5} [NSEW]\.? ?[A-Z][A-Za-z]+(?: [A-Z][A-Za-z]+)? "
    r"(?:St|Ave|Rd|Blvd|Pl|Dr|Ln|Ct)\.?\b"
)


def _jsonl(path):
    # iterate raw \n-delimited lines: splitlines() would also split on
    #  / , which json.dumps leaves unescaped inside strings
    with open(path) as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def load_verdicts() -> dict:
    verdicts = {}
    for fn in sorted(STAG.glob("*verdicts*.jsonl")):
        for v in _jsonl(fn):
            verdicts[v["id"]] = v
    return verdicts


def load_texts() -> dict:
    texts = {}
    for fn in ("sms_candidates.jsonl", "email_candidates.jsonl"):
        for r in _jsonl(STAG / fn):
            texts[r["id"]] = r
    return texts


def name_pattern():
    path = STAG / "redaction_names.json"
    if not path.exists():
        return None
    names = sorted(json.loads(path.read_text()), key=len, reverse=True)
    return re.compile(r"\b(" + "|".join(re.escape(n) for n in names) + r")\b")


def main() -> int:
    verdicts, texts = load_verdicts(), load_texts()
    names_re = name_pattern()

    for d in BASE.glob("*"):
        if d.is_dir() and d.name != "staging":
            shutil.rmtree(d)

    manifest = []
    for k, v in verdicts.items():
        if v["verdict"] != "keep" or k not in texts:
            continue
        t = texts[k]
        body = t["text"]
        if not body.strip():
            continue
        reg = v["register"]
        redact = bool(v.get("redact"))
        if reg.startswith("email") or redact:
            body = PHONE.sub("[phone]", body)
        if redact:
            body = EMAIL.sub("[email]", body)
            body = BARE_LONG_NUM.sub("[phone]", body)
            body = STREET.sub("[address]", body)
            if names_re:
                body = names_re.sub("[name]", body)
        out_dir = BASE / reg
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / f"{k}.txt").write_text(body)
        manifest.append({
            "id": k, "register": reg, "source": t["source"],
            "date": t.get("date", ""), "contact_tag": t.get("contact_tag"),
            "quality": v.get("quality", "normal"),
            "redacted_scripted": redact or reg.startswith("email"),
            "name_redacted": redact and names_re is not None,
            "sensitive_flag": bool(v.get("sensitive_flag")),
            "review_required": t.get("review_required", False),
            "reason": v["reason"],
        })

    with open(BASE / "manifest.jsonl", "w") as f:
        for m in sorted(manifest, key=lambda m: (m["register"], m["date"])):
            f.write(json.dumps(m, ensure_ascii=False) + "\n")

    counts = collections.Counter(m["register"] for m in manifest)
    print(f"built {len(manifest)} samples:", dict(sorted(counts.items())))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
