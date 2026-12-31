"""열람 등급이 적용된 검색 인덱스: BM25, 그래프 탐색, RRF 결합, Cypher 부분집합.

등급 필터는 결과가 아니라 인덱스를 만들 때 적용한다. 따라서 권한 밖 문서는 점수,
IDF 통계, 개체 별칭, 그래프 경로 어디에도 나타나지 않는다.
"""

from __future__ import annotations

import math
import re
import sqlite3
from collections import Counter, defaultdict
from dataclasses import dataclass

from .store import load_json
from .text import JOSA_RE, name_key, tokens, words

MAX_HOPS = 4
# 내용이 아니라 질문 형식을 나타내는 말은 핵심어에서 뺀다.
_FILLER = re.compile(r"무슨|무엇|어떤|어떻|어디|어느|얼마|언제|누구|왜|몇|일이$|생기|되나|인가|있나|했나")


@dataclass(frozen=True)
class Edge:
    src: str
    rel: str
    dst: str


@dataclass
class Path:
    nodes: list[str]
    edges: list[Edge]


class Index:
    def __init__(self, conn: sqlite3.Connection, level: int):
        self.level = level
        self.onto = load_json("ontology.json")
        rows = conn.execute(
            """SELECT c.id, c.text, d.id doc_id, d.title, d.date FROM l1_chunks c
               JOIN l1_documents d ON d.id = c.doc_id WHERE d.level <= ? ORDER BY c.id""",
            (level,),
        ).fetchall()
        self.chunks = {r["id"]: dict(r) for r in rows}
        self._bm25_build()
        self._graph_build(conn)

    # ---------- 어휘 검색 ----------
    def _bm25_build(self) -> None:
        self.tf = {cid: Counter(tokens(c["title"] + " " + c["text"])) for cid, c in self.chunks.items()}
        self.len = {cid: sum(tf.values()) for cid, tf in self.tf.items()}
        self.avg = sum(self.len.values()) / max(len(self.len), 1) or 1
        self.postings: dict[str, list[str]] = defaultdict(list)
        for cid, tf in self.tf.items():
            for t in tf:
                self.postings[t].append(cid)

    def idf(self, token: str) -> float:
        df = len(self.postings.get(token, ()))
        return math.log(1 + (len(self.chunks) - df + 0.5) / (df + 0.5))

    def bm25(self, query: str, k1: float = 1.2, b: float = 0.75) -> list[tuple[str, float]]:
        scores: dict[str, float] = defaultdict(float)
        for t in set(tokens(query)):
            for cid in self.postings.get(t, ()):
                f = self.tf[cid][t]
                scores[cid] += self.idf(t) * f * (k1 + 1) / (f + k1 * (1 - b + b * self.len[cid] / self.avg))
        return sorted(scores.items(), key=lambda x: (-x[1], x[0]))

    def coverage(self, query: str, *cids: str) -> float:
        """질문 핵심어가 청크(들)에 들어 있는 비율(IDF 가중). 답변 보류 판단에 쓴다."""
        text = name_key(" ".join(self.chunks[c]["title"] + self.chunks[c]["text"] for c in cids))
        weights = {w: self.idf(w) for w in set(words(query)) if len(w) >= 2 and not _FILLER.match(w)}
        # 활용형("옮기는"/"옮기던") 차이를 줄이려고 앞 두 글자도 인정한다.
        hit = sum(v for w, v in weights.items() if w in text or ("가" <= w[0] <= "힣" and w[:2] in text))
        return hit / (sum(weights.values()) or 1)

    # ---------- 그래프 ----------
    def _graph_build(self, conn: sqlite3.Connection) -> None:
        self.types = {}
        self.aliases: dict[str, Counter] = defaultdict(Counter)
        for r in conn.execute(
            """SELECT m.entity_id, m.surface, m.chunk_id, e.type FROM l2_mentions m
               JOIN l2_entities e ON e.id = m.entity_id"""
        ):
            if r["chunk_id"] in self.chunks:
                self.types[r["entity_id"]] = r["type"]
                self.aliases[r["entity_id"]][r["surface"]] += 1
        self.names = {e: max(a, key=lambda s: (a[s], len(s), s)) for e, a in self.aliases.items()}
        self.by_name = {name_key(s): e for e, a in self.aliases.items() for s in a}
        self.evidence: dict[Edge, list[str]] = defaultdict(list)
        self.adj: dict[str, list[Edge]] = defaultdict(list)
        for r in conn.execute("SELECT src, rel, dst, chunk_id FROM l2_edges ORDER BY src, rel, dst, chunk_id"):
            if r["chunk_id"] in self.chunks:
                self.evidence[Edge(r["src"], r["rel"], r["dst"])].append(r["chunk_id"])
        for e in self.evidence:
            self.adj[e.src].append(e)
            self.adj[e.dst].append(e)

    def link(self, text: str) -> list[tuple[str, str]]:
        """질문 속 개체를 찾아 (개체 ID, 뒤따르는 조사)로 돌려준다."""
        surfaces = sorted({s for a in self.aliases.values() for s in a}, key=len, reverse=True)
        if not surfaces:
            return []
        pattern = re.compile(
            r"(?<![가-힣A-Za-z0-9])(" + "|".join(map(re.escape, surfaces)) + rf")({JOSA_RE})?(?![가-힣A-Za-z0-9])", re.I
        )
        out = {}
        for m in pattern.finditer(text):
            out.setdefault(self.by_name[name_key(m[1])], m[2] or "")
        return list(out.items())

    def answer_paths(self, question: str) -> list[Path]:
        """질문이 언급한 관계를 모두 거쳐 목표 유형에 닿는 경로를 찾는다."""
        linked = self.link(question)
        target = self._target(question)
        hints = {r["name"] for r in self.onto["relations"] if re.search(r["trigger"], question)}
        if not linked or not target or not hints:
            return []
        # 취약점 영향은 구성요소 포함 관계(USES)를 따라 전파된다.
        allowed = hints | ({"USES"} if "AFFECTS" in hints else set())
        paths = []
        for start, josa in linked:
            stack = [Path([start], [])]
            while stack:
                p = stack.pop()
                used = {e.rel for e in p.edges}
                if p.edges and self.types[p.nodes[-1]] == target and hints <= used:
                    paths.append(p)
                    continue
                if len(p.edges) >= MAX_HOPS:
                    continue
                for e in self.adj[p.nodes[-1]]:
                    nxt = e.dst if e.src == p.nodes[-1] else e.src
                    if e.rel not in allowed or e.rel in used or nxt in p.nodes:
                        continue
                    # "A에 공급하는"과 "A가 공급하는"의 방향을 조사로 구분한다.
                    if not p.edges and self.types[e.src] == self.types[e.dst]:
                        if josa in ("에", "에게", "을", "를") and e.dst != start:
                            continue
                        if josa in ("이", "가", "은", "는") and e.src != start:
                            continue
                    stack.append(Path([*p.nodes, nxt], [*p.edges, e]))
        return sorted(paths, key=lambda p: (len(p.edges), p.nodes))

    def _target(self, question: str) -> str | None:
        """한국어는 핵심어가 뒤에 오므로 가장 마지막 유형 단어를 목표로 본다."""
        best = (-1, None)
        for type_, pattern in self.onto["question_targets"].items():
            for m in re.finditer(pattern, question):
                best = max(best, (m.start(), type_))
        return best[1]

    def graph(self, question: str) -> list[tuple[str, float]]:
        """정답 경로의 근거 청크, 그다음 언급된 개체의 이웃 근거 순으로 점수를 준다."""
        scores: dict[str, float] = defaultdict(float)
        for p in self.answer_paths(question):
            for e in p.edges:
                for cid in self.evidence[e]:
                    scores[cid] = max(scores[cid], 2.0)
        for start, _ in self.link(question):
            for e in self.adj[start]:
                for cid in self.evidence[e]:
                    scores[cid] = max(scores[cid], 1.0)
        return sorted(scores.items(), key=lambda x: (-x[1], x[0]))

    # ---------- 결합 ----------
    def search(self, query: str, k: int = 5, mode: str = "hybrid") -> list[dict]:
        if mode not in ("bm25", "graph", "hybrid"):
            raise ValueError("mode는 bm25, graph, hybrid 중 하나여야 합니다")
        runs = []
        if mode != "graph":
            runs.append(self.bm25(query)[:50])
        if mode != "bm25":
            runs.append(self.graph(query)[:50])
        fused: dict[str, float] = defaultdict(float)
        for run in runs:
            for rank, (cid, _) in enumerate(run):
                fused[cid] += 1 / (60 + rank)
        top = sorted(fused.items(), key=lambda x: (-x[1], x[0]))[:k]
        return [{**self.chunks[cid], "score": round(s, 5)} for cid, s in top]


# ---------- Cypher 부분집합 ----------
_NODE = re.compile(r"\(\s*(\w*)\s*(?::\s*(\w+))?\s*(?:\{\s*name\s*:\s*'([^']*)'\s*\})?\s*\)")
_REL = re.compile(r"\s*(<)?-\[\s*(?::\s*(\w+))?\s*\]-(>)?\s*")


class QueryError(ValueError):
    pass


def cypher(conn: sqlite3.Connection, index: Index, query: str) -> list[dict]:
    """MATCH (a:T {name:'x'})-[:R]->(b) RETURN a, b.name [LIMIT n] 를 SQL로 바꿔 실행한다."""
    m = re.fullmatch(r"\s*MATCH\s+(.+?)\s+RETURN\s+(.+?)(?:\s+LIMIT\s+(\d+))?\s*;?\s*", query, re.I | re.S)
    if not m:
        raise QueryError("지원 형식: MATCH 패턴 RETURN 변수 [LIMIT n]")
    pattern, returns, limit = m[1], m[2], min(int(m[3] or 100), 1000)
    nodes, rels, pos = [], [], 0
    while True:
        node = _NODE.match(pattern, pos)
        if not node:
            raise QueryError(f"노드 패턴 오류: {pattern[pos:pos + 20]!r}")
        nodes.append(node.groups())
        pos = node.end()
        if pos == len(pattern):
            break
        rel = _REL.match(pattern, pos)
        if not rel or bool(rel[1]) == bool(rel[3]):
            raise QueryError("관계는 -[:R]-> 또는 <-[:R]- 형태로 방향을 하나만 지정해야 합니다")
        rels.append((rel[2], bool(rel[1])))
        pos = rel.end()
    if len(rels) > MAX_HOPS:
        raise QueryError(f"최대 {MAX_HOPS}홉까지 지원합니다")

    sql = [
        """WITH vis_e AS (SELECT DISTINCT e.src, e.rel, e.dst FROM l2_edges e
             JOIN l1_chunks c ON c.id = e.chunk_id JOIN l1_documents d ON d.id = c.doc_id WHERE d.level <= ?),
           vis_n AS (SELECT DISTINCT n.id, n.type FROM l2_entities n JOIN l2_mentions m ON m.entity_id = n.id
             JOIN l1_chunks c ON c.id = m.chunk_id JOIN l1_documents d ON d.id = c.doc_id WHERE d.level <= ?)"""
    ]
    params: list = [index.level, index.level]
    where, first = ["1=1"], {}
    joins = ["vis_n n0"]
    for i, (rel, reverse) in enumerate(rels):
        a, b = (f"n{i + 1}", f"n{i}") if reverse else (f"n{i}", f"n{i + 1}")
        joins.append(f"vis_e e{i}")
        joins.append(f"vis_n n{i + 1}")
        where.append(f"e{i}.src = {a}.id AND e{i}.dst = {b}.id")
        if rel:
            where.append(f"e{i}.rel = ?")
            params.append(rel)
    for i, (var, type_, name) in enumerate(nodes):
        if type_:
            where.append(f"n{i}.type = ?")
            params.append(type_)
        if name is not None:
            where.append(f"n{i}.id = ?")
            params.append(index.by_name.get(name_key(name), ""))
        if var and var in first:
            where.append(f"n{i}.id = n{first[var]}.id")
        elif var:
            first[var] = i
    cols = []
    for item in returns.split(","):
        var = re.fullmatch(r"\s*(\w+)(?:\.name)?\s*", item)
        if not var or var[1] not in first:
            raise QueryError(f"RETURN에 알 수 없는 변수: {item.strip()!r}")
        cols.append(var[1])
    select = ", ".join(f"n{first[c]}.id" for c in cols)
    sql.append(f"SELECT DISTINCT {select} FROM {', '.join(joins)} WHERE {' AND '.join(where)} ORDER BY {select} LIMIT ?")
    params.append(limit)
    rows = conn.execute("\n".join(sql), params).fetchall()
    return [{c: {"name": index.names[v], "type": index.types[v]} for c, v in zip(cols, row)} for row in rows]
