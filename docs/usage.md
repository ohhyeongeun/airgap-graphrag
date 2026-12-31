# 사용과 운영

## 내 문서 넣기

한 줄에 문서 하나씩 적은 JSONL 파일을 준비합니다.

```json
{"id":"D001","title":"제목","date":"2026-07-03","category":"취약점","level":0,"body":"본문"}
```

```bash
agr pipeline --source my.jsonl
```

- `level`은 0(공개)부터 9까지의 열람 등급입니다. 빠져 있으면 공개로 보지 않고 격리합니다.
- 같은 `id`로 내용이 바뀌면 최신본을 쓰고 이전 원본은 L0에 남깁니다.
- 파일에서 문서를 빼도 이미 수집한 문서는 삭제되지 않습니다. 삭제하려면 DB를 새로 만듭니다.
- 도메인이 다르면 `ontology.json`의 기업 접미사, 유형 단서, 관계 규칙을 고쳐야 합니다.

## 설정

| 환경변수 | 설명 |
|---|---|
| `AGR_DB` | SQLite 경로. 기본값 `~/.airgap-graphrag/agr.db` |
| `AGR_TOKENS` | HTTP 토큰별 열람 등급. 예: `{"긴-무작위-문자열": 2}`. 토큰 없는 요청은 0등급 |
| `AGR_CLEARANCE` | MCP 서버의 열람 등급. 기본값 0 |
| `AGR_LLM_URL` | OpenAI 호환 주소. 예: `http://10.0.0.5:8000/v1`. 공인 IP는 차단 |
| `AGR_LLM_MODEL`, `AGR_LLM_KEY` | 모델 이름과 키 |

LLM을 설정하지 않으면 원문 문장을 그대로 뽑아 답합니다. 설정하면 LLM이 초안을 쓰되, 인용이 없거나, 질문과 무관한 문서를 인용했거나, 근거에 없는 숫자가 든 문장은 검증 단계에서 삭제됩니다. 이 검증은 단어 겹침을 보는 방식이라 의미가 뒤집힌 문장까지 잡아내지는 못합니다.

## HTTP API

| 메서드와 경로 | 본문 |
|---|---|
| `POST /api/ask` | `{"question": "..."}` |
| `POST /api/search` | `{"query": "...", "k": 5, "mode": "hybrid"}` (`bm25`, `graph`, `hybrid`) |
| `POST /api/graph` | `{"query": "MATCH ..."}` |
| `GET /api/stats` | 월별 문서 수, 취약점 노출 순위 |
| `GET /healthz`, `/readyz`, `/metrics` | 상태와 지표 |

그래프 질의는 `MATCH` 경로 하나와 `RETURN`, `LIMIT`만 지원합니다. 최대 4홉입니다.

```cypher
MATCH (v:VULN {name:'FVE-2026-1003'})-[:AFFECTS]->(c)<-[:USES]-(p:PRODUCT) RETURN p LIMIT 10
```

## MCP

MCP를 지원하는 클라이언트에 stdio 서버로 등록합니다. 도구는 `ask`, `search`, `graph_query`입니다.

```json
{"mcpServers": {"graphrag": {"command": "agr", "args": ["mcp"], "env": {"AGR_CLEARANCE": "0"}}}}
```

## 배포

```bash
docker build -t airgap-graphrag:0.1.0 .
kubectl create namespace graphrag
kubectl -n graphrag create secret generic airgap-graphrag-tokens --from-literal=tokens='{"긴-무작위-문자열":2}'
kubectl -n graphrag apply -k deploy/base
```

- `deploy/vllm`은 vLLM을 함께 띄웁니다. GPU 노드와 모델이 든 `models` PVC가 필요합니다.
- `deploy/argocd.yaml`은 GitOps 예시입니다. `.github/workflows/argocd.yml`이 임시 클러스터에서 동기화와 자동 복구를 시험합니다.
- 실제 LLM 점검은 [노트북](../notebooks/vllm_gpu_check.ipynb)을 T4 이상 GPU에서 실행합니다. `agr eval`은 LLM을 쓰지 않으므로 `scripts/llm_check.py`로 따로 잽니다.
- NetworkPolicy는 이를 지원하는 CNI에서만 적용됩니다.
- 기본 구성의 DB는 `emptyDir`이라 파드가 사라지면 감사 로그도 사라집니다. 보존하려면 영구 볼륨이나 외부 수집이 필요합니다.

## 테스트

```bash
PYTHONPATH=src python -m unittest discover -s tests
PYTHONPATH=src python -m airgap_graphrag eval
```
