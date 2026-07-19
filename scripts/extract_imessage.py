#!/usr/bin/env python3
"""Extract the author's outbound iMessages (allowlist-only, pre-cutoff) into corpus staging.

Deterministic, read-only, token-free. Design constraints:
- ONLY is_from_me=1 rows, ONLY 1:1 chats with allowlisted contacts.
- The other side of a thread is never extracted.
- Contacts are pseudonymized to register tags via personal_corpus/allowlist.json
  (git-ignored); output stays under personal_corpus/ (git-ignored).

Usage: python3 scripts/extract_imessage.py [--db PATH] [--out DIR]
"""

import argparse
import json
import plistlib
import re
import sqlite3
import sys
from pathlib import Path

APPLE_EPOCH_OFFSET = 978307200  # 2001-01-01 in unix seconds

REPO = Path(__file__).resolve().parent.parent
ALLOWLIST = REPO / "personal_corpus" / "allowlist.json"


def decode_attributed_body(blob: bytes) -> str | None:
    """Best-effort text recovery from the typedstream attributedBody blob.

    macOS >= Ventura often leaves message.text NULL and stores the string in
    an NSKeyedArchiver/typedstream blob. Full typedstream parsing is overkill;
    the message string reliably follows the first NSString/NSMutableString
    marker as a length-prefixed UTF-8 run.
    """
    if not blob:
        return None
    parts = blob.split(b"NSString", 1)
    if len(parts) < 2:
        return None
    rest = parts[1][5:]  # skip class-reference header bytes
    if not rest:
        return None
    length, pos = rest[0], 1
    if length == 0x81:  # two-byte little-endian length follows
        length = int.from_bytes(rest[1:3], "little")
        pos = 3
    try:
        return rest[pos:pos + length].decode("utf-8", errors="replace")
    except Exception:
        return None


def normalize_handle(handle_id: str) -> str:
    return re.sub(r"\D", "", handle_id)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=str(Path.home() / "Library/Messages/chat.db"))
    ap.add_argument("--out", default=str(REPO / "personal_corpus" / "staging"))
    args = ap.parse_args()

    allow = json.loads(ALLOWLIST.read_text())
    cutoff_ns = "((strftime('%s', ?) - 978307200) * 1000000000)"
    digit_to_contact = {}
    for c in allow["contacts"]:
        for d in c["digits"]:
            digit_to_contact[d] = c

    con = sqlite3.connect(f"file:{args.db}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row

    # Fail closed: a non-allowlisted handle whose 10-digit suffix collides with
    # an allowlisted number would be silently extracted, so abort instead.
    all_handles = [r[0] for r in con.execute("SELECT id FROM handle")]
    for hid in all_handles:
        digits = normalize_handle(hid)
        suffix = digits[-10:]
        allowlisted = {d for c in allow["contacts"] for d in c["digits"]}
        if (
            suffix in digit_to_contact
            and digits not in allowlisted
            and digits != "1" + suffix  # +1 country-code form of the same number
            and suffix != digits
        ):
            raise SystemExit(
                f"AMBIGUOUS HANDLE: {hid!r} shares suffix {suffix} with an "
                "allowlisted contact but is not itself allowlisted. Resolve in "
                "allowlist.json before extracting."
            )

    rows = con.execute(
        f"""
        WITH solo_chats AS (           -- strictly 1:1: exactly one handle ever
            SELECT chj.chat_id FROM chat_handle_join chj
            JOIN chat ch ON ch.ROWID = chj.chat_id AND ch.style = 45
            GROUP BY chj.chat_id HAVING COUNT(DISTINCT chj.handle_id) = 1
        )
        SELECT m.ROWID AS msg_id, m.text, m.attributedBody, h.id AS handle,
               datetime(m.date/1000000000 + 978307200, 'unixepoch') AS sent_utc
        FROM message m
        JOIN chat_message_join cmj ON cmj.message_id = m.ROWID
        JOIN solo_chats sc ON sc.chat_id = cmj.chat_id
        JOIN chat_handle_join chj ON chj.chat_id = sc.chat_id
        JOIN handle h ON h.ROWID = chj.handle_id
        WHERE m.is_from_me = 1
          AND m.associated_message_type = 0      -- no tapbacks/reactions
          AND m.date < {cutoff_ns}
        ORDER BY m.date
        """,
        (allow["cutoff"],),
    ).fetchall()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "sms_candidates.jsonl"

    seen_ids: set[int] = set()
    kept, skipped_text = 0, 0
    per_tag: dict[str, int] = {}
    with out_path.open("w") as f:
        for r in rows:
            if r["msg_id"] in seen_ids:  # a message can join to multiple handle rows
                continue
            contact = digit_to_contact.get(normalize_handle(r["handle"])[-10:]) or \
                digit_to_contact.get(normalize_handle(r["handle"]))
            if contact is None:
                continue
            seen_ids.add(r["msg_id"])
            text = r["text"] or decode_attributed_body(r["attributedBody"])
            if not text or not text.strip() or text == "￼":  # attachment-only
                skipped_text += 1
                continue
            rec = {
                "id": f"sms-{r['msg_id']}",
                "source": "imessage",
                "register": "sms",
                "contact_tag": contact["tag"],
                "review_required": bool(contact.get("review_required")),
                "date": r["sent_utc"],
                "text": text.strip(),
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            kept += 1
            per_tag[contact["tag"]] = per_tag.get(contact["tag"], 0) + 1

    print(f"wrote {kept} candidates -> {out_path}")
    print(f"skipped (empty/attachment-only): {skipped_text}")
    for tag, n in sorted(per_tag.items(), key=lambda kv: -kv[1]):
        print(f"  {tag}: {n}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
