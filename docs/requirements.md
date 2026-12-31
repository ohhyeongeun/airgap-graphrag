# 요구사항 추적표

출처: [2026년도 국가정보원 AI 전문경력직 2차 공고](https://career.nis.go.kr:4017/support/notice/1404) (2026-12-30 확인). 업무 항목은 요약해 옮겼습니다.

상태: ● 구현하고 테스트함 / ◐ 일부만 구현하거나 실행 검증이 부족함 / ○ 제외

경로는 `src/airgap_graphrag/` 기준이며, 테스트는 `tests/`에 있습니다.

| 분야 | 업무 항목 | 상태 | 구현 | 검증 |
|---|---|---|---|---|
| 1 에이전트 개발 | 백엔드 API | ● | `server.py`, `service.py` | `HttpTest` |
| | RAG·MCP 연동 | ● | `search.py`, `mcp.py` | `QueryTest`, `McpTest` |
| | 멀티 에이전트 오케스트레이션 | ● | `agents.py` | `QueryTest` |
| | 프롬프트·컨텍스트 엔지니어링 | ◐ | `agents.py` | 실제 모델 1종(Qwen2.5-1.5B)으로 측정 |
| 2 서비스 기획 | AI 서비스 기획·출시 | ◐ | README, 이 문서 | 사용자 검증 없음 |
| | 파인튜닝 | ○ | GPU와 학습 데이터 없음 | |
| 3·4 빅데이터·지식그래프 | L0–L2 데이터 레이어 | ● | `store.py`, `pipeline.py` | `PipelineTest` |
| | ETL 파이프라인과 워크플로 관리 | ● | `pipeline.py` | `PipelineTest` |
| | 개체명 인식, 관계 추출, 개체 통합 | ● | `kg.py` | `GraphBuildTest`, `agr eval` |
| | 그래프 질의 언어 | ◐ | `search.py` (Cypher 부분집합) | `test_cypher` |
| | GraphRAG 질의응답 | ● | `search.py`, `agents.py` | `test_multi_hop` |
| | Hadoop·Spark·Kafka·Trino, Delta Lake·Iceberg | ○ | 분산 클러스터가 필요함 | |
| 5 MLOps | Kubernetes 배포 | ● | `deploy/base` | CI의 kind 클러스터 |
| | 모니터링 | ◐ | `/metrics` | 대시보드와 경보 없음 |
| | LLM 서빙(vLLM) | ◐ | `deploy/vllm`, `llm.py` | Colab T4에서 같은 인자로 실행. GPU 쿠버네티스 배포는 안 함 |
| | GitOps | ● | `deploy/argocd.yaml` | CI의 kind 클러스터에서 동기화와 자동 복구 |
| 6 빅데이터 분석 | SQL 분석 | ● | `analytics.py` (윈도 함수, CTE) | `test_analytics` |
| | 머신러닝 모델 | ◐ | `analytics.py` (나이브 베이즈) | 기준선과 차이 미미 |
| 7 SW 엔지니어링·검증 | 백엔드·프론트엔드·RDBMS | ● | `server.py`, `data/index.html`, `store.py` | `HttpTest` |
| | 요구사항 기반 테스트, 산출물 | ● | 이 문서, `tests/` | CI |
| | 품질 측정 기준 | ● | `evaluate.py`의 `GATES` | `test_quality_gate` |
| | React·TypeScript | ○ | 빌드 도구 없이 동작하도록 순수 JavaScript 사용 | |
