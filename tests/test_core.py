"""파이프라인, 지식그래프, 검색, 에이전트 테스트."""

import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest import mock

from airgap_graphrag import agents, analytics, evaluate, kg, llm, pipeline, store
from airgap_graphrag.agents import ABSTAIN, Orchestrator
from airgap_graphrag.search import Index, QueryError, cypher
from airgap_graphrag.text import jamo_similarity, name_key, strip_josa


def built():
    conn = store.connect(":memory:")
    pipeline.run(conn, store.data_path("corpus.jsonl"))
    return conn


def record(**kw):
    base = {"id": "X1", "title": "제목", "date": "2026-01-01", "category": "운영", "level": 0, "body": "본문이다."}
    return {**base, **kw}


class TextTest(unittest.TestCase):
    def test_josa(self):
        self.assertEqual(strip_josa("구름다리를"), "구름다리")
        self.assertEqual(strip_josa("나이"), "나이")  # 두 글자 미만으로는 줄이지 않는다

    def test_name_key(self):
        self.assertEqual(name_key("(주)푸른고래 전자"), name_key("푸른고래전자"))


class PipelineTest(unittest.TestCase):
    def setUp(self):
        self.conn = store.connect(":memory:")
        self.addCleanup(self.conn.close)
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.src = Path(self.dir.name) / "in.jsonl"

    def write(self, *records):
        lines = [r if isinstance(r, str) else json.dumps(r, ensure_ascii=False) for r in records]
        self.src.write_text("\n".join(lines), encoding="utf-8")

    def count(self, table):
        return self.conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]

    def test_idempotent(self):
        self.write(record())
        pipeline.run(self.conn, self.src)
        res = pipeline.run(self.conn, self.src)
        self.assertEqual(res["l0_ingest"]["detail"], {"new": 0, "unchanged": 1, "quarantined": 0})
        self.assertEqual(self.count("l0_raw"), 1)

    def test_update_and_revert_keep_history(self):
        for body in ("처음이다.", "바뀌었다.", "처음이다."):
            self.write(record(body=body))
            pipeline.run(self.conn, self.src)
        self.assertEqual(self.count("l0_raw"), 3)
        self.assertEqual(self.conn.execute("SELECT body FROM l1_documents").fetchone()[0], "처음이다.")

    def test_quarantine(self):
        no_level = record()
        del no_level["level"]
        self.write("{깨진", "[]", record(title=" "), record(date="2026-13-01"), no_level, record(level=True), record(level=10))
        pipeline.run(self.conn, self.src)
        self.assertEqual(self.count("l0_quarantine"), 7)
        self.assertEqual(self.count("l1_documents"), 0)

    def test_dag_retry_and_skip(self):
        calls = []

        def flaky():
            calls.append(1)
            if len(calls) == 1:
                raise RuntimeError("일시 오류")
            return {}

        def broken():
            raise RuntimeError("고장")

        dag = pipeline.Dag(self.conn, retries=1, backoff=0)
        dag.add("flaky", flaky)
        dag.add("broken", broken, after=("flaky",))
        dag.add("child", dict, after=("broken",))
        res = dag.run()
        self.assertEqual((res["flaky"]["status"], res["flaky"]["attempts"]), ("success", 2))
        self.assertEqual(res["broken"]["status"], "failed")
        self.assertEqual(res["child"]["status"], "skipped")

    def test_failed_task_rolls_back(self):
        def partial():
            self.conn.execute("INSERT INTO l0_quarantine VALUES ('a','b','c')")
            raise RuntimeError

        dag = pipeline.Dag(self.conn, retries=0)
        dag.add("partial", partial)
        dag.run()
        self.assertEqual(self.count("l0_quarantine"), 0)


class GraphBuildTest(unittest.TestCase):
    def triples(self, *texts):
        ex = kg.Extractor(list(texts))
        return {(s.surface, r, d.surface) for t in texts for s, r, d in ex.relations(t)}

    def test_negation(self):
        self.assertEqual(self.triples("별나라전자는 달나라정밀을 인수하지 않았다."), set())

    def test_coordination_with_cue(self):
        got = self.triples("방화벽 ‘가나’는 라이브러리 ‘다라’와 라이브러리 ‘마바’를 포함한다.")
        self.assertEqual(got, {("가나", "USES", "다라"), ("가나", "USES", "마바")})

    def test_generic_words_are_not_orgs(self):
        ex = kg.Extractor(["국내 반도체 시장과 정보보안 분야"])
        self.assertNotIn("ORG", ex.names.values())

    def test_similar_but_different_names(self):
        self.assertLess(jamo_similarity("푸른고래전자", "붉은고래전자"), kg.ER_THRESHOLD)
        ids = kg.resolve(Counter({("ORG", "푸른고래전자"): 2, ("ORG", "붉은고래전자"): 1, ("ORG", "푸른고레전자"): 1}), [])
        self.assertEqual(ids[("ORG", "푸른고래전자")], ids[("ORG", "푸른고레전자")])
        self.assertNotEqual(ids[("ORG", "푸른고래전자")], ids[("ORG", "붉은고래전자")])

    def test_vuln_ids_never_fuzzy_merge(self):
        ids = kg.resolve(Counter({("VULN", "FVE-2026-1001"): 1, ("VULN", "FVE-2026-1002"): 1}), [])
        self.assertEqual(len(set(ids.values())), 2)


class FakeLLM:
    def __init__(self, text):
        self.text = text

    def chat(self, system, user):
        self.user = user
        if isinstance(self.text, Exception):
            raise self.text
        return self.text


class QueryTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.conn = built()
        cls.public, cls.secret = Index(cls.conn, 0), Index(cls.conn, 2)

    @classmethod
    def tearDownClass(cls):
        cls.conn.close()

    def test_multi_hop(self):
        res = Orchestrator(self.public).ask("FVE-2026-1001의 영향을 받는 제품을 운영하는 기업은?")
        self.assertEqual(set(res["entities"]), {"푸른고래전자", "도토리묵물류", "해파리연구원"})

    def test_direction_by_josa(self):
        ask = Orchestrator(self.public).ask
        self.assertEqual(ask("은하수달반도체가 공급하는 기업은?")["entities"], ["푸른고래전자"])
        self.assertEqual(set(ask("은하수달반도체에 공급하는 기업은?")["entities"]), {"솜사탕정밀", "무지개떡화학"})

    def test_abstain(self):
        res = Orchestrator(self.public).ask("화성 탐사선 발사 일정은?")
        self.assertTrue(res["abstained"])
        self.assertEqual(res["answer"], ABSTAIN)

    def test_acl_everywhere(self):
        name = "FVE-2026-1005"
        self.assertNotIn(name_key(name), self.public.by_name)
        self.assertEqual(self.public.idf("fve-2026-1005"), self.public.idf("없는토큰"))
        q = f"MATCH (v:VULN {{name:'{name}'}})-[:AFFECTS]->(p) RETURN p"
        self.assertEqual(cypher(self.conn, self.public, q), [])
        self.assertEqual(cypher(self.conn, self.secret, q)[0]["p"]["name"], "구름다리")
        self.assertNotIn(name, json.dumps(Orchestrator(self.public).ask(f"{name}의 영향을 받는 제품은?")["trace"]))

    def test_cypher(self):
        q = "MATCH (v:VULN {name:'FVE-2026-1003'})-[:AFFECTS]->(c)<-[:USES]-(p:PRODUCT) RETURN p.name LIMIT 10"
        self.assertEqual({r["p"]["name"] for r in cypher(self.conn, self.public, q)}, {"달빛문지기", "구름다리"})
        alias = "MATCH (o {name:'BlueWhale Electronics'})-[:ACQUIRED]->(t) RETURN o, t"
        self.assertEqual(cypher(self.conn, self.public, alias)[0]["o"]["name"], "푸른고래전자")

    def test_cypher_rejects(self):
        for q in (
            "DROP TABLE l2_edges", "MATCH (a RETURN a", "MATCH (a)-[:X]-(b) RETURN a", "MATCH (a) RETURN b",
            "MATCH " + "-[]->".join(["(a)"] + ["()"] * 5) + " RETURN a",
        ):
            with self.subTest(q), self.assertRaises(QueryError):
                cypher(self.conn, self.public, q)
        # 이름에 든 SQL은 값으로만 취급된다.
        self.assertEqual(cypher(self.conn, self.public, "MATCH (a {name:'x\" OR 1=1 --'}) RETURN a"), [])

    def test_llm_claims_are_verified(self):
        fake = FakeLLM(
            "만료 30일 전 경보를 추가한다 [D020-1]\n장애는 99분간 이어졌다 [D020-1]\n"
            "근거 없는 문장이다\n비공개 문서 인용이다 [D023-1]"
        )
        res = Orchestrator(self.public, fake).ask("구름다리 접속이 중단된 원인과 재발 방지책은?")
        self.assertEqual([c["text"] for c in res["claims"]], ["만료 30일 전 경보를 추가한다"])
        self.assertNotIn("FVE-2026-1005", fake.user)

    def test_llm_citation_formats(self):
        text, q = "만료 30일 전 경보를 추가한다", "구름다리 접속이 중단된 원인과 재발 방지책은?"
        for cite, want in (
            ("[ D020-1 ]", ["D020-1"]),
            ("[D020-1, D009-1]", ["D020-1", "D009-1"]),
            ("[D020-1][D009-1]", ["D020-1", "D009-1"]),
        ):
            with self.subTest(cite):
                self.assertEqual(agents._cites(f"{text} {cite}"), want)
        res = Orchestrator(self.public, FakeLLM(f"{text} [ D020-1 ]")).ask(q)
        self.assertEqual(res["claims"], [{"text": text, "citations": ["D020-1"]}])
        # 표기를 너그럽게 읽어도 열람할 수 없거나, 없거나, 질문과 무관한 문서를 하나라도 인용하면 탈락한다.
        for cite in ("[ D023-1 ]", "[D020-1, D023-1]", "[D020-1, D009-1]", "[X900-1]", "(D020-1)", ""):
            with self.subTest(cite):
                res = Orchestrator(self.public, FakeLLM(f"{text} {cite}")).ask(q)
                self.assertEqual(res["writer"], "extractive")

    def test_llm_irrelevant_claims_are_dropped(self):
        # 실제 모델이 낸 문장들. 인용한 문서에는 있지만 질문의 답이 아니다.
        fake = FakeLLM(
            "디버그 모드를 끄고 로그 접근 권한을 제한해야 한다. [D005-2]\n외부 공유 기능을 끄는 것이 임시 조치다. [D016-2]\n"
            "별도의 조치는 필요하지 않다. [D017-2]"
        )
        res = Orchestrator(self.public, fake).ask("로그에 접속 토큰이 평문으로 남는 문제의 임시 조치는?")
        self.assertEqual([c["text"] for c in res["claims"]], ["디버그 모드를 끄고 로그 접근 권한을 제한해야 한다."])
        fake = FakeLLM("FVE-2026-1002는 나이테로그에 영향을 준다. [D005-1]")
        self.assertTrue(Orchestrator(self.public, fake).ask("FVE-2026-9999의 영향을 받는 제품은?")["abstained"])

    def test_llm_failure_falls_back(self):
        for bad in (OSError("연결 실패"), "근거 없음"):
            with self.subTest(bad):
                res = Orchestrator(self.public, FakeLLM(bad)).ask("구름다리 접속이 중단된 원인과 재발 방지책은?")
                self.assertEqual(res["writer"], "extractive")
                self.assertFalse(res["abstained"])

    def test_analytics(self):
        months = analytics.monthly(self.conn, 0)
        self.assertEqual(sum(m["docs"] for m in months), 22)
        self.assertEqual(analytics.exposure(self.conn, 0)[0]["vulns"], 3)

    def test_quality_gate(self):
        res = evaluate.evaluate(self.conn)
        self.assertTrue(res["passed"], res["failures"])


class LlmGuardTest(unittest.TestCase):
    def test_public_address_blocked(self):
        with mock.patch("socket.getaddrinfo", return_value=[(2, 1, 6, "", ("8.8.8.8", 443))]):
            with self.assertRaises(ValueError):
                llm.assert_internal("https://api.example.com/v1")

    def test_private_allowed(self):
        llm.assert_internal("http://127.0.0.1:8000/v1")

    def test_scheme(self):
        with self.assertRaises(ValueError):
            llm.assert_internal("file:///etc/passwd")


if __name__ == "__main__":
    unittest.main()
