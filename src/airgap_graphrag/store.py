"""SQLite 저장소. L0(원본) → L1(정제) → L2(지식) 레이어를 테이블 접두사로 구분한다."""

from __future__ import annotations

import json
import os
import sqlite3
from importlib import resources
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS l0_raw(
  seq INTEGER PRIMARY KEY AUTOINCREMENT, doc_id TEXT NOT NULL, sha TEXT NOT NULL,
  payload TEXT NOT NULL, ingested_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP);
CREATE INDEX IF NOT EXISTS ix_raw_doc ON l0_raw(doc_id, seq);
CREATE TABLE IF NOT EXISTS l0_quarantine(
  sha TEXT PRIMARY KEY, reason TEXT NOT NULL, payload TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS l1_documents(
  id TEXT PRIMARY KEY, title TEXT NOT NULL, date TEXT NOT NULL, category TEXT NOT NULL,
  level INTEGER NOT NULL CHECK(level BETWEEN 0 AND 9), body TEXT NOT NULL, sha TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS l1_chunks(
  id TEXT PRIMARY KEY, doc_id TEXT NOT NULL REFERENCES l1_documents(id) ON DELETE CASCADE,
  text TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS ix_chunk_doc ON l1_chunks(doc_id);
CREATE TABLE IF NOT EXISTS l2_entities(id TEXT PRIMARY KEY, type TEXT NOT NULL, name TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS l2_mentions(
  entity_id TEXT NOT NULL REFERENCES l2_entities(id), surface TEXT NOT NULL,
  chunk_id TEXT NOT NULL REFERENCES l1_chunks(id));
CREATE INDEX IF NOT EXISTS ix_mention_entity ON l2_mentions(entity_id);
CREATE INDEX IF NOT EXISTS ix_mention_chunk ON l2_mentions(chunk_id);
CREATE TABLE IF NOT EXISTS l2_edges(
  src TEXT NOT NULL REFERENCES l2_entities(id), rel TEXT NOT NULL,
  dst TEXT NOT NULL REFERENCES l2_entities(id), chunk_id TEXT NOT NULL REFERENCES l1_chunks(id),
  PRIMARY KEY(src, rel, dst, chunk_id));
CREATE INDEX IF NOT EXISTS ix_edge_dst ON l2_edges(dst, rel);
CREATE TABLE IF NOT EXISTS ops_runs(
  id INTEGER PRIMARY KEY AUTOINCREMENT, task TEXT NOT NULL, status TEXT NOT NULL,
  attempts INTEGER NOT NULL, seconds REAL NOT NULL, detail TEXT NOT NULL,
  at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP);
CREATE TABLE IF NOT EXISTS ops_audit(
  id INTEGER PRIMARY KEY AUTOINCREMENT, at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
  channel TEXT NOT NULL, level INTEGER NOT NULL, action TEXT NOT NULL, input TEXT NOT NULL,
  doc_ids TEXT NOT NULL);
"""


def default_db() -> str:
    return os.environ.get("AGR_DB") or str(Path.home() / ".airgap-graphrag" / "agr.db")


def connect(path: str | None = None) -> sqlite3.Connection:
    path = path or default_db()
    if path != ":memory:":
        Path(path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, timeout=10, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys=ON")
    conn.executescript(SCHEMA)
    return conn


def data_path(name: str) -> Path:
    return Path(str(resources.files("airgap_graphrag") / "data" / name))


def load_json(name: str) -> dict:
    return json.loads(data_path(name).read_text(encoding="utf-8"))


def audit(conn: sqlite3.Connection, channel: str, level: int, action: str, text: str, doc_ids: list[str]) -> None:
    with conn:
        conn.execute(
            "INSERT INTO ops_audit(channel, level, action, input, doc_ids) VALUES (?,?,?,?,?)",
            (channel, level, action, text, json.dumps(sorted(set(doc_ids)))),
        )
