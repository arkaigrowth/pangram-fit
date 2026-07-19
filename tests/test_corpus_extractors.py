"""Regression tests for the V2 corpus extraction scripts.

Pinned from the 2026-07-06 Codex review findings: wrapped attribution headers,
forward blocks, whitespace-prefixed quotes, stacked signatures, list-shaped
dumps, group-chat exclusion, and suffix-collision fail-closed behavior.
All fixtures are synthetic — no personal data.
"""

import importlib.util
import json
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
SCRIPTS = REPO / "scripts"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


gmail = _load("extract_gmail_dump")
imsg = _load("extract_imessage")


class TestCleanBody:
    def test_wrapped_on_wrote_header_stripped(self):
        body = (
            "my actual reply\r\n\r\n"
            "On Mon, Dec 27, 2021 at 11:10 PM Some Person <x@example.com>\r\n"
            "wrote:\r\n\r\n> quoted line\r\n"
        )
        assert gmail.clean_body(body) == "my actual reply"

    def test_single_line_on_wrote_header_stripped(self):
        body = "reply\r\nOn Thu, Nov 4, 2021 at 2:41 PM A B <a@b.c> wrote:\r\n> q\r\n"
        assert gmail.clean_body(body) == "reply"

    def test_prose_starting_with_on_survives(self):
        body = "On balance I think this works.\r\nOn Fridays we ship.\r\n"
        assert "On balance" in gmail.clean_body(body)
        assert "On Fridays" in gmail.clean_body(body)

    def test_begin_forwarded_message_stripped(self):
        body = "fyi\r\n\r\nBegin forwarded message:\r\n\r\nsecret third-party text\r\n"
        out = gmail.clean_body(body)
        assert out == "fyi"
        assert "secret" not in out

    def test_dashed_forward_block_stripped(self):
        body = "see below\r\n---------- Forwarded message ---------\r\nother text\r\n"
        assert gmail.clean_body(body) == "see below"

    def test_whitespace_prefixed_quote_lines_stripped(self):
        body = "mine\r\n > their quoted words\r\n>> deeper\r\n"
        out = gmail.clean_body(body)
        assert "their quoted words" not in out
        assert out == "mine"

    def test_sent_from_my_iphone_footer_stripped(self):
        body = "short reply\r\n\r\nSent from my iPhone\r\n"
        assert gmail.clean_body(body) == "short reply"

    def test_stacked_name_and_footer_signature_stripped(self):
        body = "content\r\n\r\nJane Doe\r\n202-555-0100\r\n\r\nSent from my iPad\r\n"
        assert gmail.clean_body(body, author_name="Jane Doe") == "content"

    def test_name_only_signature_stripped(self):
        body = "content here\r\n\r\nJane Doe\r\n"
        assert gmail.clean_body(body, author_name="Jane Doe") == "content here"

    def test_signature_name_is_configurable(self):
        # With the generic default (no author configured) an arbitrary trailing
        # name is left in place; supplying the name is what strips it.
        body = "content\r\n\r\nJane Doe\r\n"
        assert "Jane Doe" in gmail.clean_body(body, author_name="")
        assert gmail.clean_body(body, author_name="Jane Doe") == "content"


class TestDumpShapes:
    def test_list_shaped_dump_supported(self, tmp_path, monkeypatch):
        out = tmp_path / "email_candidates.jsonl"
        monkeypatch.setattr(gmail, "OUT", out)
        dump = tmp_path / "dump.json"
        dump.write_text(json.dumps([
            {"id": "aa11", "to": "x@y.z", "subject": "s", "emailTs": "2021-01-01", "body": "hello there friend"}
        ]))
        monkeypatch.setattr(sys, "argv", ["extract_gmail_dump.py", str(dump)])
        assert gmail.main() == 0
        recs = [json.loads(l) for l in out.read_text().splitlines()]
        assert recs[0]["id"] == "email-aa11"


def _mini_chatdb(path, handles, chats, messages):
    """chats: {chat_id: (style, [handle_ids])}; messages: (rowid, handle-chat_id, text, date_ns)"""
    con = sqlite3.connect(path)
    con.executescript(
        """
        CREATE TABLE handle (ROWID INTEGER PRIMARY KEY, id TEXT);
        CREATE TABLE chat (ROWID INTEGER PRIMARY KEY, style INT);
        CREATE TABLE chat_handle_join (chat_id INT, handle_id INT);
        CREATE TABLE chat_message_join (chat_id INT, message_id INT);
        CREATE TABLE message (ROWID INTEGER PRIMARY KEY, text TEXT,
            attributedBody BLOB, is_from_me INT, associated_message_type INT,
            date INT);
        """
    )
    for rowid, hid in handles:
        con.execute("INSERT INTO handle VALUES (?,?)", (rowid, hid))
    for cid, (style, hids) in chats.items():
        con.execute("INSERT INTO chat VALUES (?,?)", (cid, style))
        for h in hids:
            con.execute("INSERT INTO chat_handle_join VALUES (?,?)", (cid, h))
    for rowid, cid, text, date_ns in messages:
        con.execute("INSERT INTO message VALUES (?,?,NULL,1,0,?)", (rowid, text, date_ns))
        con.execute("INSERT INTO chat_message_join VALUES (?,?)", (cid, rowid))
    con.commit()
    con.close()


def _run_extractor(db, out_dir, allowlist, monkeypatch):
    allow_path = out_dir / "allowlist.json"
    allow_path.write_text(json.dumps(allowlist))
    monkeypatch.setattr(imsg, "ALLOWLIST", allow_path)
    monkeypatch.setattr(sys, "argv",
        ["extract_imessage.py", "--db", str(db), "--out", str(out_dir / "staging")])
    return imsg.main()


ALLOW = {"cutoff": "2022-01-01", "contacts": [
    {"tag": "sms-test", "digits": ["7735551234"]}
]}
OLD = 600_000_000 * 1_000_000_000  # ~2020, safely pre-cutoff


class TestIMessagePrivacyGates:
    def test_group_chat_message_excluded(self, tmp_path, monkeypatch):
        db = tmp_path / "chat.db"
        _mini_chatdb(db,
            handles=[(1, "+17735551234"), (2, "+17739990000")],
            chats={10: (45, [1, 2])},          # style 45 but TWO handles
            messages=[(100, 10, "group text", OLD)])
        assert _run_extractor(db, tmp_path, ALLOW, monkeypatch) == 0
        out = tmp_path / "staging" / "sms_candidates.jsonl"
        assert out.read_text().strip() == ""   # nothing extracted

    def test_solo_chat_message_extracted(self, tmp_path, monkeypatch):
        db = tmp_path / "chat.db"
        _mini_chatdb(db,
            handles=[(1, "+17735551234")],
            chats={10: (45, [1])},
            messages=[(100, 10, "hey there pal", OLD)])
        assert _run_extractor(db, tmp_path, ALLOW, monkeypatch) == 0
        recs = [json.loads(l) for l in
                (tmp_path / "staging" / "sms_candidates.jsonl").read_text().splitlines()]
        assert len(recs) == 1 and recs[0]["contact_tag"] == "sms-test"

    def test_foreign_suffix_collision_aborts(self, tmp_path, monkeypatch):
        db = tmp_path / "chat.db"
        _mini_chatdb(db,
            handles=[(1, "+17735551234"), (2, "+447735551234")],  # UK collision
            chats={10: (45, [1])},
            messages=[(100, 10, "hi", OLD)])
        with pytest.raises(SystemExit):
            _run_extractor(db, tmp_path, ALLOW, monkeypatch)

    def test_nanp_country_code_variant_allowed(self, tmp_path, monkeypatch):
        db = tmp_path / "chat.db"
        _mini_chatdb(db,
            handles=[(1, "+17735551234"), (2, "7735551234")],  # same number, two forms
            chats={10: (45, [1])},
            messages=[(100, 10, "hi", OLD)])
        assert _run_extractor(db, tmp_path, ALLOW, monkeypatch) == 0

    def test_post_cutoff_message_excluded(self, tmp_path, monkeypatch):
        db = tmp_path / "chat.db"
        recent = 790_000_000 * 1_000_000_000  # ~2026
        _mini_chatdb(db,
            handles=[(1, "+17735551234")],
            chats={10: (45, [1])},
            messages=[(100, 10, "recent", recent)])
        assert _run_extractor(db, tmp_path, ALLOW, monkeypatch) == 0
        assert (tmp_path / "staging" / "sms_candidates.jsonl").read_text().strip() == ""
