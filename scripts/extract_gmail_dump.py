#!/usr/bin/env python3
"""Turn a gmail-multi batch-read JSON dump into corpus email candidates.

Strips quoted replies, forwarded blocks, and the mechanical signature
(name + phone) so only the author's own composed prose survives. Sign-off
words ("Best,", "Thanks,") are kept, they are part of the register's voice.

The signature name is configurable: pass ``author_name`` to ``clean_body`` or
set the ``CORPUS_AUTHOR_NAME`` environment variable. With no name configured,
only the ``-- `` delimiter block and "Sent from my ..." footers are stripped.

Usage: python3 scripts/extract_gmail_dump.py DUMP.json [DUMP2.json ...]
Appends to personal_corpus/staging/email_candidates.jsonl (deduped by id).
"""

import json
import os
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
OUT = REPO / "personal_corpus" / "staging" / "email_candidates.jsonl"

# Generic default: no author name unless one is configured via the environment.
DEFAULT_AUTHOR_NAME = os.environ.get("CORPUS_AUTHOR_NAME", "")

# Attribution headers may wrap across lines (Gmail wraps at ~78 cols), so the
# "On <date> ... wrote:" pattern must span newlines. The bounded lookahead keeps
# it from swallowing prose sentences that merely start with "On".
QUOTE_START = re.compile(
    r"^On [A-Z][a-z]{2,8},? .{0,200}?(wrote|écrit):"
    r"|^-{4,} ?Forwarded message ?-{4,}"
    r"|^Begin forwarded message:"
    r"|^From: .*@",
    re.M | re.S,
)


def build_signature_re(author_name: str = "") -> "re.Pattern[str]":
    """Signature/footer stripper. When ``author_name`` is set, a trailing
    "<name>\\n<phone>?" block is also removed; otherwise only the ``-- ``
    delimiter block and "Sent from my ..." footers are stripped."""
    alts = [r"\n-- \n.*$"]
    if author_name:
        alts.append(
            r"\n" + re.escape(author_name)
            + r"\s*(\n\(?\d{3}\)?[ .-]?\d{3}[ .-]?\d{4}\s*)?$"
        )
    alts.append(r"\nSent from my [A-Za-z ]+\s*$")
    return re.compile("|".join(alts), re.S)


def clean_body(body: str, author_name: str = DEFAULT_AUTHOR_NAME) -> str:
    signature = build_signature_re(author_name)
    text = body.replace("\r\n", "\n")
    m = QUOTE_START.search(text)
    if m:
        text = text[: m.start()]
    text = "\n".join(l for l in text.splitlines() if not l.lstrip().startswith(">"))
    while True:  # signatures/footers can stack (name block + Sent-from-my)
        stripped = signature.sub("", text.rstrip())
        if stripped == text:
            break
        text = stripped
    return text.strip()


def main() -> int:
    existing = set()
    if OUT.exists():
        with OUT.open() as f:
            existing = {json.loads(l)["id"] for l in f if l.strip()}

    n = 0
    with OUT.open("a") as out:
        for path in sys.argv[1:]:
            data = json.loads(Path(path).read_text())
            msgs = data if isinstance(data, list) else data.get("messages", [])
            for msg in msgs:
                mid = f"email-{msg['id']}"
                if mid in existing:
                    continue
                text = clean_body(msg.get("body") or "")
                rec = {
                    "id": mid,
                    "source": "gmail-sent",
                    "register": "email-unclassified",
                    "to": msg.get("to", ""),
                    "subject": msg.get("subject", ""),
                    "date": msg.get("emailTs", msg.get("date", "")),
                    "has_attachments": bool(msg.get("hasAttachments")),
                    "text": text,
                }
                out.write(json.dumps(rec, ensure_ascii=False) + "\n")
                existing.add(mid)
                n += 1
    print(f"appended {n} candidates -> {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
