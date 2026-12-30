"""SQL 집계와 문서 분류 모델(다항 나이브 베이즈)."""

from __future__ import annotations

import math
import sqlite3
from collections import Counter, defaultdict

from .text import tokens


def monthly(conn: sqlite3.Connection, level: int) -> list[dict]:
    """월별·분류별 문서 수와 전월 대비 증감."""
    return [
        dict(r)
        for r in conn.execute(
            """WITH m AS (SELECT DISTINCT substr(date,1,7) month FROM l1_documents WHERE level <= :lv),
                    k AS (SELECT DISTINCT category FROM l1_documents WHERE level <= :lv),
                    c AS (SELECT m.month, k.category, COUNT(d.id) docs FROM m CROSS JOIN k
                          LEFT JOIN l1_documents d ON substr(d.date,1,7) = m.month
                               AND d.category = k.category AND d.level <= :lv
                          GROUP BY m.month, k.category)
               SELECT month, category, docs,
                      docs - LAG(docs) OVER (PARTITION BY category ORDER BY month) AS delta
               FROM c ORDER BY month, category""",
            {"lv": level},
        )
    ]


def exposure(conn: sqlite3.Connection, level: int) -> list[dict]:
    """취약점 → (구성요소 →) 제품 → 운영 기업으로 이어지는 노출 건수 순위."""
    return [
        dict(r)
        for r in conn.execute(
            """WITH e AS (SELECT DISTINCT x.src, x.rel, x.dst FROM l2_edges x
                          JOIN l1_chunks c ON c.id = x.chunk_id JOIN l1_documents d ON d.id = c.doc_id
                          WHERE d.level <= ?),
                    hit AS (SELECT a.src vuln, a.dst product FROM e a WHERE a.rel = 'AFFECTS'
                            UNION
                            SELECT a.src, u.src FROM e a JOIN e u ON u.dst = a.dst AND u.rel = 'USES'
                            WHERE a.rel = 'AFFECTS')
               SELECT o.src AS entity_id, COUNT(DISTINCT h.vuln) AS vulns, COUNT(DISTINCT h.product) AS products
               FROM hit h JOIN e o ON o.dst = h.product AND o.rel = 'OPERATES'
               GROUP BY o.src ORDER BY vulns DESC, products DESC, o.src""",
            (level,),
        )
    ]


class NaiveBayes:
    def fit(self, texts: list[str], labels: list[str]) -> NaiveBayes:
        self.prior = Counter(labels)
        self.counts: dict[str, Counter] = defaultdict(Counter)
        for t, y in zip(texts, labels, strict=True):
            self.counts[y].update(tokens(t))
        self.vocab = {t for c in self.counts.values() for t in c}
        self.total = {y: sum(c.values()) for y, c in self.counts.items()}
        return self

    def predict(self, text: str) -> str:
        n = sum(self.prior.values())

        def score(y: str) -> float:
            denom = self.total[y] + len(self.vocab)
            return math.log(self.prior[y] / n) + sum(
                math.log((self.counts[y][t] + 1) / denom) for t in tokens(text) if t in self.vocab
            )

        return max(sorted(self.prior), key=score)


def classifier_report(conn: sqlite3.Connection) -> dict:
    """표본이 작아 leave-one-out으로 평가하고 최빈값 기준선과 함께 보고한다."""
    rows = conn.execute("SELECT title || ' ' || body t, category y FROM l1_documents ORDER BY id").fetchall()
    x, y = [r["t"] for r in rows], [r["y"] for r in rows]
    hits = base = 0
    for i in range(len(x)):
        tx, ty = x[:i] + x[i + 1 :], y[:i] + y[i + 1 :]
        hits += NaiveBayes().fit(tx, ty).predict(x[i]) == y[i]
        base += Counter(sorted(ty)).most_common(1)[0][0] == y[i]
    return {"n": len(x), "loo_accuracy": round(hits / len(x), 3), "majority_baseline": round(base / len(x), 3)}
