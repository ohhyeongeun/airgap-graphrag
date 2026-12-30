"""MCP 서버(stdio, 줄 단위 JSON-RPC 2.0). 외부 에이전트가 지식그래프를 도구로 쓰게 한다."""

from __future__ import annotations

import json
import sys
from typing import TextIO

from . import __version__
from .search import QueryError
from .service import BadInput, Service

VERSIONS = ("2025-06-18", "2025-03-26", "2024-11-05")


def _schema(props: dict, required: list[str]) -> dict:
    return {"type": "object", "properties": props, "required": required, "additionalProperties": False}


TOOLS = [
    {
        "name": "ask",
        "description": "문서와 지식그래프를 근거로 질문에 답한다. 근거가 없으면 보류한다.",
        "inputSchema": _schema({"question": {"type": "string"}}, ["question"]),
    },
    {
        "name": "search",
        "description": "문서 청크를 검색한다.",
        "inputSchema": _schema(
            {
                "query": {"type": "string"},
                "k": {"type": "integer", "minimum": 1, "maximum": 50},
                "mode": {"type": "string", "enum": ["bm25", "graph", "hybrid"]},
            },
            ["query"],
        ),
    },
    {
        "name": "graph_query",
        "description": "읽기 전용 Cypher 부분집합. 예: MATCH (v:VULN)-[:AFFECTS]->(c) RETURN v, c LIMIT 10",
        "inputSchema": _schema({"query": {"type": "string"}}, ["query"]),
    },
]


class McpServer:
    def __init__(self, service: Service, level: int):
        self.calls = {
            "ask": lambda question=None: service.ask(level, question),
            "search": lambda query=None, k=5, mode="hybrid": service.search(level, query, k, mode),
            "graph_query": lambda query=None: service.graph(level, query),
        }

    def handle(self, msg: object) -> dict | None:
        if not isinstance(msg, dict) or msg.get("jsonrpc") != "2.0" or not isinstance(msg.get("method"), str):
            return self._error(None, -32600, "잘못된 요청")
        if "id" not in msg:
            return None  # 알림에는 응답하지 않는다.
        mid, method = msg["id"], msg["method"]
        params = msg.get("params") or {}
        if not isinstance(params, dict):
            return self._error(mid, -32602, "params는 객체여야 합니다")
        if method == "initialize":
            asked = params.get("protocolVersion")
            return self._ok(
                mid,
                {
                    "protocolVersion": asked if asked in VERSIONS else VERSIONS[0],
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "airgap-graphrag", "version": __version__},
                },
            )
        if method == "ping":
            return self._ok(mid, {})
        if method == "tools/list":
            return self._ok(mid, {"tools": TOOLS})
        if method == "tools/call":
            fn, args = self.calls.get(params.get("name")), params.get("arguments") or {}
            if fn is None or not isinstance(args, dict):
                return self._error(mid, -32602, "알 수 없는 도구 또는 잘못된 인자")
            try:
                text, failed = json.dumps(fn(**args), ensure_ascii=False), False
            except (BadInput, QueryError, TypeError) as exc:
                text, failed = str(exc), True
            except Exception as exc:
                print(repr(exc), file=sys.stderr)
                text, failed = "내부 오류가 발생했습니다", True
            return self._ok(mid, {"content": [{"type": "text", "text": text}], "isError": failed})
        return self._error(mid, -32601, f"지원하지 않는 메서드: {method}")

    @staticmethod
    def _ok(mid, result: dict) -> dict:
        return {"jsonrpc": "2.0", "id": mid, "result": result}

    @staticmethod
    def _error(mid, code: int, message: str) -> dict:
        return {"jsonrpc": "2.0", "id": mid, "error": {"code": code, "message": message}}

    def serve(self, stdin: TextIO, stdout: TextIO) -> None:
        for line in stdin:
            if not line.strip():
                continue
            try:
                res = self.handle(json.loads(line))
            except json.JSONDecodeError:
                res = self._error(None, -32700, "JSON 구문 오류")
            if res is not None:
                stdout.write(json.dumps(res, ensure_ascii=False) + "\n")
                stdout.flush()
