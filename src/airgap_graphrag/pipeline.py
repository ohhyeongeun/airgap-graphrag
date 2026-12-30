"""수집 → 정제 → 지식그래프 파이프라인과 작은 DAG 실행기."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import time
from collections.abc import Callable
from datetime import date
from graphlib import TopologicalSorter
from pathlib import Path

from . import kg
from .text import nfc, sentences

CHUNK_SENTENCES = 2


class Dag:
    """의존 순서대로 실행하고 실패 시 재시도한다. 상위 작업이 실패하면 하위 작업은 건너뛴다."""

    def __init__(self, conn: sqlite3.Connection, retries: int = 1, backoff: float = 0.1):
        self.conn, self.retries, self.backoff = conn, retries, backoff
        self.tasks: dict[str, tuple[Callable[[], dict], tuple[str, ...]]] = {}

    def add(self, name: str, fn: Callable[[], dict], after: tuple[str, ...] = ()) -> None:
        self.tasks[name] = (fn, after)

    def run(self) -> dict[str, dict]:
        results: dict[str, dict] = {}
        for name in TopologicalSorter({n: deps for n, (_, deps) in self.tasks.items()}).static_order():
            fn, deps = self.tasks[name]
            if any(results[d]["status"] != "success" for d in deps):
                results[name] = {"status": "skipped", "attempts": 0, "seconds": 0.0, "detail": {}}
            else:
                results[name] = self._attempt(fn)
            r = results[name]
            with self.conn:
                self.conn.execute(
                    "INSERT INTO ops_runs(task, status, attempts, seconds, detail) VALUES (?,?,?,?,?)",
                    (name, r["status"], r["attempts"], r["seconds"], json.dumps(r["detail"], ensure_ascii=False)),
                )
        return results

    def _attempt(self, fn: Callable[[], dict]) -> dict:
        start = time.perf_counter()
        for attempt in range(1, self.retries + 2):
            try:
                with self.conn:  # 작업 하나가 트랜잭션 하나다.
                    detail, status = fn(), "success"
                break
            except Exception as exc:  # 실패 내용은 실행 이력에 남긴다.
                detail, status = {"error": f"{type(exc).__name__}: {exc}"}, "failed"
                if attempt <= self.retries:
                    time.sleep(self.backoff * 2 ** (attempt - 1))
        return {"status": status, "attempts": attempt, "seconds": round(time.perf_counter() - start, 4), "detail": detail}


def check(record: object) -> str | None:
    """품질 규칙. 통과하면 None, 아니면 격리 사유를 돌려준다."""
    if not isinstance(record, dict):
        return "JSON 객체가 아님"
    for field in ("id", "title", "date", "category", "body"):
        if not isinstance(record.get(field), str) or not record[field].strip():
            return f"필수 필드 누락: {field}"
    try:
        date.fromisoformat(record["date"])
    except ValueError:
        return "날짜 형식 오류"
    # 등급이 없으면 공개로 간주하지 않고 격리한다.
    level = record.get("level")
    if type(level) is not int or not 0 <= level <= 9:
        return "열람 등급 누락 또는 범위 오류"
    return None


def ingest(conn: sqlite3.Connection, source: Path) -> dict:
    stats = {"new": 0, "unchanged": 0, "quarantined": 0}
    with source.open(encoding="utf-8") as fh:
        for line in fh:
            line = nfc(line.strip())
            if not line:
                continue
            sha = hashlib.sha256(line.encode()).hexdigest()
            try:
                record = json.loads(line)
                reason = check(record)
            except json.JSONDecodeError:
                reason = "JSON 구문 오류"
            if reason:
                conn.execute("INSERT OR IGNORE INTO l0_quarantine VALUES (?,?,?)", (sha, reason, line))
                stats["quarantined"] += 1
                continue
            last = conn.execute(
                "SELECT sha FROM l0_raw WHERE doc_id=? ORDER BY seq DESC LIMIT 1", (record["id"],)
            ).fetchone()
            if last and last["sha"] == sha:
                stats["unchanged"] += 1
                continue
            conn.execute("INSERT INTO l0_raw(doc_id, sha, payload) VALUES (?,?,?)", (record["id"], sha, line))
            stats["new"] += 1
    return stats


def refine(conn: sqlite3.Connection) -> dict:
    """문서별 최신 원본 중 바뀐 것만 L1에 반영한다."""
    rows = conn.execute(
        """SELECT r.doc_id, r.sha, r.payload FROM l0_raw r
           JOIN (SELECT doc_id, MAX(seq) seq FROM l0_raw GROUP BY doc_id) m ON m.seq = r.seq
           LEFT JOIN l1_documents d ON d.id = r.doc_id
           WHERE d.sha IS NULL OR d.sha <> r.sha"""
    ).fetchall()
    if rows:
        # L2는 L1에서 언제든 재생성되는 파생 데이터이므로 먼저 비운다.
        kg.clear(conn)
    for row in rows:
        rec = json.loads(row["payload"])
        conn.execute("DELETE FROM l1_documents WHERE id=?", (rec["id"],))
        conn.execute(
            "INSERT INTO l1_documents VALUES (?,?,?,?,?,?,?)",
            (rec["id"], rec["title"].strip(), rec["date"], rec["category"], rec["level"], rec["body"].strip(), row["sha"]),
        )
        sents = sentences(rec["body"])
        for i in range(0, len(sents), CHUNK_SENTENCES):
            conn.execute(
                "INSERT INTO l1_chunks VALUES (?,?,?)",
                (f"{rec['id']}-{i // CHUNK_SENTENCES + 1}", rec["id"], " ".join(sents[i : i + CHUNK_SENTENCES])),
            )
    return {"updated": len(rows)}


def run(conn: sqlite3.Connection, source: Path) -> dict[str, dict]:
    dag = Dag(conn)
    dag.add("l0_ingest", lambda: ingest(conn, source))
    dag.add("l1_refine", lambda: refine(conn), after=("l0_ingest",))
    dag.add("l2_graph", lambda: kg.build(conn), after=("l1_refine",))
    return dag.run()
