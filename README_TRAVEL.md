# Before You Go — 해외여행 법·주의사항 RAG

영국 외교부(FCDO) 해외여행 권고(GOV.UK, 226개국)를 근거로
"일본에서 운전할 때 주의할 점은?", "싱가포르에 껌 가져가도 돼?" 같은 질문에 답합니다.
기존 FastAPI + LangChain + pgvector RAG 파이프라인을 재사용했습니다.

## 실행 순서
```bash
pip install -r requirements.txt        # beautifulsoup4 추가됨
docker compose up -d                   # 기존 pgvector

python fetch_travel_advice.py          # GOV.UK Content API → data/travel_advice/*.json (226개국, 1~2분)
python ingest_travel.py --init         # travel_advice 테이블 생성
python ingest_travel.py                # 임베딩 적재 (먼저 해 보려면: python ingest_travel.py japan thailand singapore united-arab-emirates)
python ingest_travel.py --hnsw         # HNSW 인덱스

python evaluate_travel.py              # Recall@5 / MRR / 나라 추출 정확도
python evaluate_travel.py --abstain    # 문서에 없는 질문 보류율
fastapi dev main.py                    # /travel/chat, /travel/chat/stream, /travel/search, /travel/countries
```

## 구조와 이유
| 단계 | 방식 | 이유 |
|---|---|---|
| 수집 | `gov.uk/api/content/foreign-travel-advice/<나라>` JSON | HTML 스크래핑보다 단순하고 파트(Entry requirements, Safety and security…)가 나뉘어 옴 |
| 청킹 | h2/h3 소제목 단위 (1500자 넘는 것만 재분할) | 소제목 하나가 곧 주제(예: "Smoking and e-cigarette bans")라 인용이 깔끔 |
| 메타데이터 | country_slug, part 컬럼 + URL, 소제목, 업데이트 날짜 | 나라 필터를 SQL WHERE로, 답변에 출처 링크 |
| 질문 이해 | LLM 1회로 (나라, 영어 검색어) 추출 | 문서는 영어·질문은 한국어 → BM25가 동작하려면 영어 검색어 필요, 다른 나라 문서 섞임 방지 |
| 검색 | 나라 필터 vector + BM25 → RRF(c=60) | 기존 하이브리드와 같은 방식 |
| 답변 | 문서 근거만, [문서 N] 인용, 근거 없으면 answerable=false | 비자·운전면허 요건은 영국 국민 기준임을 명시 |

출처 표기: Contains public sector information licensed under the Open Government Licence v3.0.
