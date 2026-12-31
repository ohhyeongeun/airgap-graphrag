"""실제 LLM을 붙여 평가 질문을 돌린다. `agr eval`은 LLM을 쓰지 않으므로 따로 잰다.

사용: AGR_LLM_URL=http://127.0.0.1:8000/v1 AGR_LLM_MODEL=local python scripts/llm_check.py [결과.json]
LLM 호출이 하나라도 실패하거나 낮은 등급의 프롬프트에 제한 문서가 들어가면 종료 코드 1.
답변 품질 수치는 모델에 따라 달라지므로 기록만 하고 합격 기준으로 쓰지 않는다.
"""

from __future__ import annotations

import json
import statistics
import sys
import time

from airgap_graphrag import pipeline, store
from airgap_graphrag.agents import Orchestrator
from airgap_graphrag.llm import LLM
from airgap_graphrag.search import Index


class Recorder:
    """프롬프트와 응답 원문을 남긴다. 실패는 그대로 다시 던져 제품 코드의 대체 경로를 타게 한다."""

    def __init__(self, llm: LLM):
        self.llm, self.calls = llm, []

    def chat(self, system: str, user: str) -> str:
        call = {"prompt": user, "raw": None, "error": None}
        self.calls.append(call)
        start = time.perf_counter()
        try:
            call["raw"] = self.llm.chat(system, user)
            return call["raw"]
        except Exception as exc:
            call["error"] = repr(exc)
            raise
        finally:
            call["seconds"] = round(time.perf_counter() - start, 2)


def score(questions: list[dict], index: Index, llm: Recorder | None) -> tuple[dict, list[dict]]:
    orch, rows = Orchestrator(index, llm), []
    for q in questions:
        res = orch.ask(q["q"])
        row = {
            "q": q["q"], "answer": res["answer"], "writer": res["writer"], "abstained": res["abstained"],
            "cited_gold": bool({s["doc_id"] for s in res["sources"]} & set(q["docs"])), "answerable": bool(q["docs"]),
        }
        if llm:
            call = llm.calls[-1]
            row |= {k: call[k] for k in ("raw", "error", "seconds")}
            row["llm_lines"] = sum(bool(s.strip()) for s in (call["raw"] or "").splitlines())
            # 그래프 경로 문장은 LLM이 쓴 것이 아니므로 뺀다.
            row["llm_kept"] = sum(" (경로: " not in c["text"] for c in res["claims"]) if res["writer"] == "llm" else 0
        rows.append(row)
    yes, no = [r for r in rows if r["answerable"]], [r for r in rows if not r["answerable"]]
    return {
        "answer_accuracy": round(sum(r["cited_gold"] for r in yes) / len(yes), 3),
        "abstain_accuracy": round(sum(r["abstained"] for r in no) / len(no), 3),
    }, rows


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8")
    llm = LLM.from_env()
    if llm is None:
        print("AGR_LLM_URL을 설정하세요", file=sys.stderr)
        return 2
    gold = store.load_json("golden.json")
    conn = store.connect(":memory:")
    pipeline.run(conn, store.data_path("corpus.jsonl"))
    public, rec = Index(conn, 0), Recorder(llm)
    base, _ = score(gold["questions"], public, None)
    with_llm, rows = score(gold["questions"], public, rec)

    leaks = 0
    for case in gold["acl"]:
        for level in range(case["min_level"]):
            Orchestrator(Index(conn, level), rec).ask(case["q"])
            leaks += any(f"<문서 id={d}-" in rec.calls[-1]["prompt"] for d in case["docs"])
    conn.close()

    errors = sum(c["error"] is not None for c in rec.calls)
    summary = {
        "model": llm.model,
        "llm_calls": len(rec.calls),
        "llm_errors": errors,
        "restricted_docs_in_prompt": leaks,
        "median_seconds": statistics.median(c["seconds"] for c in rec.calls),
        "llm_lines": sum(r["llm_lines"] for r in rows),
        "llm_lines_kept_by_verifier": sum(r["llm_kept"] for r in rows),
        "questions_with_llm_text_in_answer": sum(r["llm_kept"] > 0 for r in rows),
        "with_llm": with_llm,
        "without_llm": base,
    }
    if len(sys.argv) > 1:
        with open(sys.argv[1], "w", encoding="utf-8") as f:
            json.dump({"summary": summary, "rows": rows}, f, ensure_ascii=False, indent=2)
    for r in rows:
        print(f"\nQ. {r['q']}\n  LLM 원문: {r['raw']!r}\n  최종 답변: {r['answer']!r} (LLM 문장 {r['llm_kept']}/{r['llm_lines']} 통과)")
    print("\n" + json.dumps(summary, ensure_ascii=False, indent=2))
    return 1 if errors or leaks else 0


if __name__ == "__main__":
    raise SystemExit(main())
