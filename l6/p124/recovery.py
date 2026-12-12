"""Replay the approval and purchase examples against a local SQLite service."""

import hashlib
import json
import sqlite3
import tempfile
from pathlib import Path


SCHEMA = """
create table if not exists approvals (k text primary key, digest text, snapshot text, decision text);
create table if not exists ledger (k text primary key, digest text, snapshot text, payload text);
create table if not exists readings (task text, source text, snapshot text, result text,
                                     primary key(task,source));
"""
PAYLOAD = {"contract": "C-240", "performer": "集团授权维修点",
           "parts": ["集团", 4800], "labor": ["客户", 1200]}
SNAP = "2026-08-24/r3"


def encoded(obj):
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def connect(path):
    db = sqlite3.connect(path)
    db.executescript(SCHEMA)
    return db


def digest(payload):
    return hashlib.sha256(encoded(payload).encode()).hexdigest()


def review(db, key, payload, snapshot, decision="approved"):
    with db:
        db.execute("insert into approvals values(?,?,?,?)", (key, digest(payload), snapshot, decision))


def submit(db, events, call, key, payload, snapshot, *, allowed=True, lose_receipt=False):
    version = (digest(payload), snapshot)
    approval = db.execute("select digest,snapshot,decision from approvals where k=?", (key,)).fetchone()
    events.append([call, "proposed", key])
    if approval and approval[2] == "refused":
        events.append([call, "reviewer_refused", key, approval[1]])
    if not allowed or approval != (*version, "approved"):
        events.append([call, "denied"])
        return "denied"
    events.append([call, "dispatched", key])
    with db:
        cursor = db.execute("insert into ledger values(?,?,?,?) on conflict(k) do nothing",
                            (key, *version, encoded(payload)))
        stored = db.execute("select digest,snapshot from ledger where k=?", (key,)).fetchone()
        if stored != version:
            raise ValueError("business key already binds another preview")
        event = "created" if cursor.rowcount else "reused"
    events.append([call, event, key])
    if lose_receipt:
        events.append([call, "receipt_lost"])
        return "unknown"
    return key


def service_example(path):
    db = connect(path)
    events = []
    review(db, "normal/v1", PAYLOAD, SNAP)
    result = submit(db, events, "normal-1", "normal/v1", PAYLOAD, SNAP)
    assert result == "normal/v1"
    review(db, "denied/v1", PAYLOAD, SNAP, "refused")
    result = submit(db, events, "denied-1", "denied/v1", PAYLOAD, SNAP)
    assert result == "denied"
    denied_rows = db.execute("select count(*) from ledger where k='denied/v1'").fetchone()[0]
    assert denied_rows == 0
    events.append(["lookup", "denied/v1", denied_rows])
    review(db, "draft/v1", PAYLOAD, SNAP)
    result = submit(db, events, "write-1", "draft/v1", PAYLOAD, SNAP, lose_receipt=True)
    assert result == "unknown"
    db.close()
    db = connect(path)
    old = db.execute("select digest from ledger where k='draft/v1'").fetchone()
    events.append(["lookup", "draft/v1", old[0]])
    assert old[0] == digest(PAYLOAD)
    result = submit(db, events, "write-2", "draft/v1", PAYLOAD, SNAP)
    assert result == "draft/v1"
    changed = {**PAYLOAD, "parts": ["集团", 5000]}
    result = submit(db, events, "changed-1", "draft/v1", changed, SNAP)
    assert result == "denied"
    review(db, "draft/v2", changed, SNAP)
    result = submit(db, events, "changed-2", "draft/v2", changed, SNAP)
    assert result == "draft/v2"
    ledger = [list(row) for row in db.execute("select k,digest,snapshot,payload from ledger order by k")]
    assert [r[0] for r in ledger] == ["draft/v1", "draft/v2", "normal/v1"]
    db.close()
    return {"events": events, "ledger": ledger}


def purchase_example(path):
    db = connect(path)
    events = []
    def read(source, attempt, value=None):
        events.append([source, "read", attempt, "timeout" if value is None else "saved"])
        if value is not None:
            with db:
                db.execute("insert into readings values(?,?,?,?)", ("purchase", source, "v1", value))
    read("A", 1, "报价 4800")
    read("B", 1, "已登记的交期冲突")
    read("C", 1)
    db.close()
    db = connect(path)
    known = {row[0] for row in db.execute("select source from readings where task='purchase'")}
    assert known == {"A", "B"}
    for source in ("A", "B", "C"):
        if source in known:
            events.append([source, "reuse", "v1"])
        else:
            read(source, 2, "已经核对交期")
    preview = {"recipient": "采购经办", "body": "请复核报价与交期。"}
    review(db, "send/v1", preview, "vendor/v1")
    result = submit(db, events, "no-role", "send/v1", preview, "vendor/v1", allowed=False)
    assert result == "denied"
    result = submit(db, events, "new-evidence", "send/v1", preview, "vendor/v2")
    assert result == "denied"
    result = submit(db, events, "send-1", "send/v1", preview, "vendor/v1", lose_receipt=True)
    assert result == "unknown"
    db.close()
    db = connect(path)
    receipt = db.execute("select digest from ledger where k='send/v1'").fetchone()
    events.append(["lookup", "send/v1", receipt[0]])
    assert receipt[0] == digest(preview)
    result = submit(db, events, "send-2", "send/v1", preview, "vendor/v1")
    assert result == "send/v1"
    rows = db.execute("select k,snapshot from ledger").fetchall()
    assert rows == [("send/v1", "vendor/v1")]
    db.close()
    return {"events": events, "read_calls": {k: sum(e[:2] == [k, "read"] for e in events) for k in "ABC"},
            "send_ledger": rows}


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        print(json.dumps({"draft": service_example(root / "draft.db"),
                          "purchase": purchase_example(root / "purchase.db")}, ensure_ascii=False, indent=2))
