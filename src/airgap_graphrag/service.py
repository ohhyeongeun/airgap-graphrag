"""HTTP와 MCP가 함께 쓰는 서비스 계층. 입력 검증, 인덱스 캐시, 감사 로그를 담당한다."""

from __future__ import annotations

import threading

from . import analytics, store
from .agents import Orchestrator
from .llm import LLM
from .search import Index, cypher

MAX_INPUT = 500


class BadInput(ValueError):
    pass


def _text(value: object, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise BadInput(f"{name}은(는) 비어 있지 않은 문자열이어야 합니다")
    if len(value) > MAX_INPUT:
        raise BadInput(f"{name}은(는) {MAX_INPUT}자 이하여야 합니다")
    return value.strip()


class Service:
    def __init__(self, db: str | None = None, channel: str = "http"):
        self.db, self.channel = db or store.default_db(), channel
        self.llm = LLM.from_env()
        self._cache: dict[int, tuple[int, Index]] = {}
        self._lock = threading.Lock()

    def _open(self, level: int):
        """파이프라인이 다시 돌면 실행 ID가 바뀌어 인덱스도 새로 만든다."""
        conn = store.connect(self.db)
        try:
            version = conn.execute("SELECT COALESCE(MAX(id),0) FROM ops_runs").fetchone()[0]
            with self._lock:
                if self._cache.get(level, (-1,))[0] != version:
                    self._cache[level] = (version, Index(conn, level))
                return conn, self._cache[level][1]
        except BaseException:
            conn.close()
            raise

    def ready(self) -> bool:
        conn = store.connect(self.db)
        try:
            return conn.execute("SELECT COUNT(*) FROM l2_entities").fetchone()[0] > 0
        finally:
            conn.close()

    def ask(self, level: int, question: object) -> dict:
        question = _text(question, "question")
        conn, ix = self._open(level)
        try:
            res = Orchestrator(ix, self.llm).ask(question)
            store.audit(conn, self.channel, level, "ask", question, [s["doc_id"] for s in res["sources"]])
            return res
        finally:
            conn.close()

    def search(self, level: int, query: object, k: object = 5, mode: object = "hybrid") -> list[dict]:
        query = _text(query, "query")
        if type(k) is not int or not 1 <= k <= 50:
            raise BadInput("k는 1~50 사이 정수여야 합니다")
        if mode not in ("bm25", "graph", "hybrid"):
            raise BadInput("mode는 bm25, graph, hybrid 중 하나여야 합니다")
        conn, ix = self._open(level)
        try:
            hits = ix.search(query, k, mode)
            store.audit(conn, self.channel, level, "search", query, [h["doc_id"] for h in hits])
            return hits
        finally:
            conn.close()

    def graph(self, level: int, query: object) -> list[dict]:
        query = _text(query, "query")
        conn, ix = self._open(level)
        try:
            rows = cypher(conn, ix, query)
            store.audit(conn, self.channel, level, "graph", query, [])
            return rows
        finally:
            conn.close()

    def stats(self, level: int) -> dict:
        conn, ix = self._open(level)
        try:
            return {
                "documents": len({c["doc_id"] for c in ix.chunks.values()}),
                "entities": len(ix.names),
                "relations": len(ix.evidence),
                "monthly": analytics.monthly(conn, level),
                "exposure": [
                    {"name": ix.names[r["entity_id"]], "vulns": r["vulns"], "products": r["products"]}
                    for r in analytics.exposure(conn, level)
                ],
            }
        finally:
            conn.close()
