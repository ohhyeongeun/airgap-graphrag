"""명령행 진입점: agr {pipeline,ask,graph,stats,eval,serve,mcp}"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from . import evaluate, pipeline, store
from .mcp import McpServer
from .search import QueryError
from .server import make_server
from .service import BadInput, Service


def show(obj: object) -> None:
    print(json.dumps(obj, ensure_ascii=False, indent=2))


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdin, sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(prog="agr", description="폐쇄망 한국어 GraphRAG 에이전트 플랫폼")
    ap.add_argument("--db", default=None, help="SQLite 경로(기본: AGR_DB 또는 ~/.airgap-graphrag/agr.db)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pipeline", help="L0→L1→L2 파이프라인 실행")
    p.add_argument("--source", type=Path, default=store.data_path("corpus.jsonl"))
    for name, arg in (("ask", "question"), ("graph", "query")):
        p = sub.add_parser(name)
        p.add_argument(arg)
        p.add_argument("--level", type=int, default=0, help="열람 등급(0~9)")
    p = sub.add_parser("stats")
    p.add_argument("--level", type=int, default=0)
    sub.add_parser("eval", help="품질 평가. 기준 미달이면 종료 코드 1")
    p = sub.add_parser("serve", help="HTTP API와 웹 화면")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8080)
    sub.add_parser("mcp", help="MCP stdio 서버(등급은 AGR_CLEARANCE)")
    a = ap.parse_args(argv)

    if a.cmd == "pipeline":
        conn = store.connect(a.db)
        try:
            res = pipeline.run(conn, a.source)
        finally:
            conn.close()
        show(res)
        return 0 if all(r["status"] == "success" for r in res.values()) else 1
    if a.cmd == "eval":
        # 운영 DB와 무관하게 항상 내장 평가 말뭉치로 측정한다.
        conn = store.connect(":memory:")
        pipeline.run(conn, store.data_path("corpus.jsonl"))
        res = evaluate.evaluate(conn)
        conn.close()
        show(res)
        return 0 if res["passed"] else 1
    if a.cmd == "serve":
        server = make_server(a.host, a.port, a.db)
        print(f"http://{a.host}:{server.server_port}", file=sys.stderr)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
        return 0
    if a.cmd == "mcp":
        level = int(os.environ.get("AGR_CLEARANCE", "0"))
        McpServer(Service(a.db, "mcp"), level).serve(sys.stdin, sys.stdout)
        return 0
    svc = Service(a.db, "cli")
    try:
        if a.cmd == "ask":
            show(svc.ask(a.level, a.question))
        elif a.cmd == "graph":
            show(svc.graph(a.level, a.query))
        else:
            show(svc.stats(a.level))
    except (BadInput, QueryError) as exc:
        print(exc, file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
