"""HTTP API, 웹 화면, 상태 점검, Prometheus 지표."""

from __future__ import annotations

import hmac
import json
import os
import sys
import threading
import time
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .search import QueryError
from .service import BadInput, Service
from .store import data_path

MAX_BODY = 16_384
BUCKETS = (0.005, 0.025, 0.1, 0.5, 2.5, 10)
ROUTES = {"/", "/healthz", "/readyz", "/metrics", "/api/ask", "/api/search", "/api/graph", "/api/stats"}


class Metrics:
    def __init__(self):
        self.lock = threading.Lock()
        self.requests: Counter = Counter()
        self.buckets: Counter = Counter()
        self.sum = 0.0
        self.count = self.abstained = 0

    def observe(self, path: str, status: int, seconds: float) -> None:
        # 임의 경로가 라벨을 무한히 늘리지 못하게 한다.
        path = path if path in ROUTES else "other"
        with self.lock:
            self.requests[(path, status)] += 1
            self.sum += seconds
            self.count += 1
            for b in BUCKETS:
                self.buckets[b] += seconds <= b

    def render(self) -> str:
        with self.lock:
            lines = ["# TYPE agr_http_requests_total counter"]
            lines += [f'agr_http_requests_total{{path="{p}",status="{s}"}} {n}' for (p, s), n in sorted(self.requests.items())]
            lines.append("# TYPE agr_http_request_seconds histogram")
            lines += [f'agr_http_request_seconds_bucket{{le="{b}"}} {self.buckets[b]}' for b in BUCKETS]
            lines += [
                f'agr_http_request_seconds_bucket{{le="+Inf"}} {self.count}',
                f"agr_http_request_seconds_sum {self.sum:.6f}",
                f"agr_http_request_seconds_count {self.count}",
                "# TYPE agr_answers_abstained_total counter",
                f"agr_answers_abstained_total {self.abstained}",
            ]
        return "\n".join(lines) + "\n"


def parse_tokens(raw: str) -> dict[str, int]:
    tokens = json.loads(raw or "{}")
    if not isinstance(tokens, dict) or any(type(v) is not int or not 0 <= v <= 9 or not k for k, v in tokens.items()):
        raise ValueError('AGR_TOKENS는 {"토큰": 등급(0~9)} 형식의 JSON이어야 합니다')
    return tokens


def make_server(host: str, port: int, db: str | None = None, tokens: dict[str, int] | None = None) -> ThreadingHTTPServer:
    service, metrics = Service(db), Metrics()
    tokens = parse_tokens(os.environ.get("AGR_TOKENS", "")) if tokens is None else tokens
    page = data_path("index.html").read_bytes()

    class Handler(BaseHTTPRequestHandler):
        server_version = "airgap-graphrag"
        sys_version = ""
        timeout = 15

        def _send(self, status: int, body: object, ctype: str = "application/json; charset=utf-8") -> None:
            data = body if isinstance(body, bytes) else (
                body.encode() if isinstance(body, str) else json.dumps(body, ensure_ascii=False).encode()
            )
            self.status = status
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Cache-Control", "no-store")
            self.send_header(
                "Content-Security-Policy",
                "default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; connect-src 'self'; "
                "base-uri 'none'; form-action 'none'; frame-ancestors 'none'",
            )
            self.end_headers()
            self.wfile.write(data)

        def _level(self) -> int | None:
            """등급은 요청 본문이 아니라 토큰에서만 정한다. 토큰이 없으면 공개 등급(0)."""
            header = self.headers.get("Authorization")
            if header is None:
                return 0
            given = header.removeprefix("Bearer ").encode()
            level = None
            for token, lv in tokens.items():
                if hmac.compare_digest(token.encode(), given):
                    level = lv
            return level

        def _body(self) -> dict:
            try:
                size = int(self.headers.get("Content-Length", ""))
            except ValueError:
                raise BadInput("Content-Length가 필요합니다") from None
            if not 0 < size <= MAX_BODY:
                self.close_connection = True
                raise BadInput(f"본문은 1~{MAX_BODY}바이트여야 합니다")
            try:
                data = json.loads(self.rfile.read(size))
            except ValueError:
                raise BadInput("본문이 올바른 JSON이 아닙니다") from None
            if not isinstance(data, dict):
                raise BadInput("본문은 JSON 객체여야 합니다")
            return data

        def _handle(self, routes: dict) -> None:
            start, self.status = time.perf_counter(), 500
            path = self.path.split("?", 1)[0]
            try:
                fn = routes.get(path)
                if fn is None:
                    self._send(405 if path in ROUTES else 404, {"error": "지원하지 않는 경로 또는 메서드입니다"})
                    return
                level = self._level()
                if level is None:
                    self._send(401, {"error": "토큰이 올바르지 않습니다"})
                    return
                fn(level)
            except (BadInput, QueryError) as exc:
                self._send(400, {"error": str(exc)})
            except (ConnectionError, TimeoutError):
                self.close_connection = True
            except Exception as exc:
                print(json.dumps({"event": "error", "path": path, "error": repr(exc)}, ensure_ascii=False), file=sys.stderr)
                self._send(500, {"error": "내부 오류가 발생했습니다"})
            finally:
                metrics.observe(path, self.status, time.perf_counter() - start)

        def do_GET(self) -> None:
            self._handle(
                {
                    "/": lambda _: self._send(200, page, "text/html; charset=utf-8"),
                    "/healthz": lambda _: self._send(200, {"status": "ok"}),
                    "/readyz": lambda _: self._ready(),
                    "/metrics": lambda _: self._send(200, metrics.render(), "text/plain; version=0.0.4"),
                    "/api/stats": lambda lv: self._send(200, service.stats(lv)),
                }
            )

        def do_POST(self) -> None:
            self._handle({"/api/ask": self._ask, "/api/search": self._search, "/api/graph": self._graph})

        def _ready(self) -> None:
            ok = service.ready()
            self._send(200 if ok else 503, {"ready": ok})

        def _ask(self, level: int) -> None:
            res = service.ask(level, self._body().get("question"))
            if res["abstained"]:
                with metrics.lock:
                    metrics.abstained += 1
            self._send(200, res)

        def _search(self, level: int) -> None:
            b = self._body()
            self._send(200, {"hits": service.search(level, b.get("query"), b.get("k", 5), b.get("mode", "hybrid"))})

        def _graph(self, level: int) -> None:
            self._send(200, {"rows": service.graph(level, self._body().get("query"))})

        def log_message(self, fmt: str, *args) -> None:
            # 질문 내용은 접근 로그가 아니라 감사 테이블에만 남긴다.
            print(json.dumps({"event": "http", "client": self.client_address[0], "line": fmt % args}), file=sys.stderr)

    ThreadingHTTPServer.daemon_threads = True
    return ThreadingHTTPServer((host, port), Handler)
