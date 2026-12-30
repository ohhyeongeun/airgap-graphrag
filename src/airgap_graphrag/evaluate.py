"""품질 평가와 배포 게이트. 기준에 못 미치면 CLI가 0이 아닌 코드로 끝난다."""

from __future__ import annotations

import sqlite3
from itertools import combinations

from . import analytics
from .agents import Orchestrator
from .search import Index
from .store import load_json
from .text import name_key

GATES = {
    "er_f1": 0.95,
    "re_precision": 0.95,
    "re_recall": 0.90,
    "hybrid_recall@5": 0.85,
    "graph_answer_f1": 0.85,
    "answer_accuracy": 0.90,
    "abstain_accuracy": 0.75,
    "acl_leaks": 0,  # 상한값
}


def prf(pred: set, gold: set) -> tuple[float, float, float]:
    tp = len(pred & gold)
    p, r = tp / len(pred) if pred else 0.0, tp / len(gold) if gold else 0.0
    return p, r, 2 * p * r / (p + r) if p + r else 0.0


def evaluate(conn: sqlite3.Connection) -> dict:
    gold = load_json("golden.json")
    full, public = Index(conn, 9), Index(conn, 0)
    out: dict = {}
    failures: list[dict] = []

    # 개체 통합: 같은 개체로 묶인 표기 쌍 기준
    want = {frozenset(map(str, p)) for c in gold["clusters"] for p in combinations(c, 2)}
    got = {
        frozenset(p)
        for e, a in full.aliases.items() if full.types[e] == "ORG"
        for p in combinations(a, 2)
    }
    out["er_precision"], out["er_recall"], out["er_f1"] = prf(got, want)

    # 관계 추출: 별칭 차이는 무시하고 정규 개체 기준으로 비교
    def eid(name: str) -> str:
        return full.by_name.get(name_key(name), name)

    want_t = {(eid(s), r, eid(d)) for s, r, d in gold["triples"]}
    got_t = {(e.src, e.rel, e.dst) for e in full.evidence}
    out["re_precision"], out["re_recall"], out["re_f1"] = prf(got_t, want_t)
    failures += [{"kind": "관계 누락", "item": " ".join(t)} for t in sorted(want_t - got_t)]
    failures += [{"kind": "관계 오검출", "item": " ".join(t)} for t in sorted(got_t - want_t)]

    # 검색: 공개 등급 기준
    answerable = [q for q in gold["questions"] if q["docs"]]
    for mode in ("bm25", "graph", "hybrid"):
        recall = mrr = 0.0
        for q in answerable:
            docs = list(dict.fromkeys(h["doc_id"] for h in public.search(q["q"], 50, mode)))
            recall += len(set(docs[:5]) & set(q["docs"])) / min(len(q["docs"]), 5)
            mrr += next((1 / (i + 1) for i, d in enumerate(docs) if d in q["docs"]), 0.0)
        out[f"{mode}_recall@5"], out[f"{mode}_mrr"] = recall / len(answerable), mrr / len(answerable)

    # 답변: 정답 문서를 인용했는가, 개체 집합이 맞는가, 모르면 보류하는가
    orch = Orchestrator(public)
    f1s, cited, abstained = [], 0, 0
    unanswerable = [q for q in gold["questions"] if not q["docs"]]
    for q in gold["questions"]:
        res = orch.ask(q["q"])
        if not q["docs"]:
            abstained += res["abstained"]
            if not res["abstained"]:
                failures.append({"kind": "보류 실패", "item": q["q"]})
            continue
        ok = bool({s["doc_id"] for s in res["sources"]} & set(q["docs"]))
        cited += ok
        if not ok:
            failures.append({"kind": "정답 문서 미인용", "item": q["q"]})
        if "entities" in q:
            f1 = prf({eid(e) for e in res["entities"]}, {eid(e) for e in q["entities"]})[2]
            f1s.append(f1)
            if f1 < 1:
                failures.append({"kind": "개체 답변 불일치", "item": f"{q['q']} → {res['entities']}"})
    out["graph_answer_f1"] = sum(f1s) / len(f1s)
    out["answer_accuracy"] = cited / len(answerable)
    out["abstain_accuracy"] = abstained / len(unanswerable)

    # 열람 등급: 낮은 등급에서 절대 보이면 안 되고, 충분한 등급에서는 보여야 한다
    leaks = 0
    for case in gold["acl"]:
        for level in range(case["min_level"] + 1):
            ix = Index(conn, level)
            res = Orchestrator(ix).ask(case["q"])
            seen = {s["doc_id"] for s in res["sources"]} | {h["doc_id"] for h in ix.search(case["q"], 50)}
            visible = bool(seen & set(case["docs"]))
            if level < case["min_level"]:
                leaks += visible
            elif not visible:
                failures.append({"kind": "권한이 있는데 미노출", "item": case["q"]})
    out["acl_leaks"] = leaks

    out = {k: round(v, 3) for k, v in out.items()}
    gates = {k: out[k] <= v if k == "acl_leaks" else out[k] >= v for k, v in GATES.items()}
    return {
        "metrics": out,
        "classifier": analytics.classifier_report(conn),
        "gates": gates,
        "passed": all(gates.values()),
        "failures": failures,
    }
