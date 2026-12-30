"""HTTP와 MCP를 실제 서버·프로세스로 띄워 확인한다."""

import json
import os
import subprocess
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from airgap_graphrag import pipeline, store
from airgap_graphrag.server import make_server, parse_tokens

SRC = str(Path(__file__).resolve().parents[1] / "src")


class Base(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dir = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.dir.cleanup)
        cls.db = str(Path(cls.dir.name) / "t.db")
        conn = store.connect(cls.db)
        pipeline.run(conn, store.data_path("corpus.jsonl"))
        conn.close()


class HttpTest(Base):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.server = make_server("127.0.0.1", 0, cls.db, {"secret-token": 2})
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()
        cls.addClassCleanup(cls.server.server_close)
        cls.addClassCleanup(cls.server.shutdown)

    def call(self, path, body=None, token=None, raw=None):
        data = raw if raw is not None else (json.dumps(body).encode() if body is not None else None)
        req = urllib.request.Request(f"http://127.0.0.1:{self.server.server_port}{path}", data)
        if token:
            req.add_header("Authorization", f"Bearer {token}")
        try:
            with urllib.request.urlopen(req, timeout=10) as res:
                return res.status, res.read().decode()
        except urllib.error.HTTPError as exc:
            with exc:
                return exc.code, exc.read().decode()

    def test_health_page_metrics(self):
        for path in ("/", "/healthz", "/readyz", "/api/stats"):
            self.assertEqual(self.call(path)[0], 200, path)
        self.assertIn('path="/healthz",status="200"', self.call("/metrics")[1])

    def test_clearance_comes_from_token_only(self):
        q = {"question": "FVE-2026-1005의 영향을 받는 제품은?", "level": 9}
        self.assertTrue(json.loads(self.call("/api/ask", q)[1])["abstained"])
        self.assertEqual(json.loads(self.call("/api/ask", q, "secret-token")[1])["entities"], ["구름다리"])
        self.assertEqual(self.call("/api/ask", q, "wrong")[0], 401)

    def test_bad_requests(self):
        cases = [
            ("/api/ask", {"question": ""}), ("/api/ask", {"question": 1}), ("/api/ask", {"question": "가" * 501}),
            ("/api/search", {"query": "가", "k": 0}), ("/api/search", {"query": "가", "mode": []}),
            ("/api/graph", {"query": "DELETE"}), ("/api/ask", []),
        ]
        for path, body in cases:
            with self.subTest(body=body):
                self.assertEqual(self.call(path, body)[0], 400)
        self.assertEqual(self.call("/api/ask", raw=b"{")[0], 400)
        self.assertEqual(self.call("/none")[0], 404)
        self.assertEqual(self.call("/api/ask")[0], 405)

    def test_audit(self):
        self.call("/api/search", {"query": "감사 확인용 질의"})
        conn = store.connect(self.db)
        try:
            row = conn.execute("SELECT * FROM ops_audit WHERE input='감사 확인용 질의'").fetchone()
        finally:
            conn.close()
        self.assertEqual((row["action"], row["level"]), ("search", 0))

    def test_token_config(self):
        self.assertEqual(parse_tokens(""), {})
        for bad in ('{"a": 10}', '{"": 1}', "[1]", '{"a": true}'):
            with self.subTest(bad), self.assertRaises(ValueError):
                parse_tokens(bad)


class McpTest(Base):
    def test_session(self):
        def msg(mid, method, **params):
            return {"jsonrpc": "2.0", "id": mid, "method": method, "params": params}

        lines = [
            msg(1, "initialize", protocolVersion="2025-03-26"),
            {"jsonrpc": "2.0", "method": "notifications/initialized"},
            msg(2, "tools/list"),
            msg(3, "tools/call", name="ask", arguments={"question": "솜사탕정밀을 인수한 회사는?"}),
            msg(4, "tools/call", name="graph_query", arguments={"query": "틀린 질의"}),
            msg(5, "tools/call", name="search", arguments={"query": "로그", "nope": 1}),
            msg(6, "unknown"),
        ]
        text = "\n".join(json.dumps(x, ensure_ascii=False) for x in lines) + "\n{깨진\n"
        env = {**os.environ, "PYTHONPATH": SRC, "AGR_CLEARANCE": "0"}
        proc = subprocess.run(
            [sys.executable, "-m", "airgap_graphrag", "--db", self.db, "mcp"],
            input=text.encode(), capture_output=True, env=env, timeout=30,
        )
        out = [json.loads(line) for line in proc.stdout.decode().splitlines()]
        self.assertEqual(len(out), 7, proc.stderr.decode())  # 알림에는 응답이 없다
        by_id = {o["id"]: o for o in out}
        self.assertEqual(by_id[1]["result"]["protocolVersion"], "2025-03-26")
        self.assertEqual({t["name"] for t in by_id[2]["result"]["tools"]}, {"ask", "search", "graph_query"})
        self.assertIn("푸른고래전자", by_id[3]["result"]["content"][0]["text"])
        self.assertTrue(by_id[4]["result"]["isError"])
        self.assertTrue(by_id[5]["result"]["isError"])
        self.assertEqual(by_id[6]["error"]["code"], -32601)
        self.assertEqual(by_id[None]["error"]["code"], -32700)


if __name__ == "__main__":
    unittest.main()
