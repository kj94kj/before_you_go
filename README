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
python evaluate_travel.py --abstain    # 보류율(답하면 안 되는 10문항) / 오보류율(답해야 하는 40문항)
python evaluate_travel.py --check      # 정답 키워드가 문서에 아직 있는지 확인 (LLM·DB 불필요)
fastapi dev main.py                    # /travel/chat, /travel/chat/stream, /travel/search, /travel/countries
```

## 구조와 이유
| 단계 | 방식 | 이유 |
|---|---|---|
| 수집 | `gov.uk/api/content/foreign-travel-advice/<나라>` JSON | HTML 스크래핑보다 단순하고 파트(Entry requirements, Safety and security…)가 나뉘어 옴 |
| 청킹 | h2/h3 소제목 단위 (1500자 넘는 것만 재분할) | 소제목 하나가 곧 주제(예: "Smoking and e-cigarette bans")라 인용이 깔끔 |
| 메타데이터 | country_slug, part 컬럼 + URL, 소제목, 업데이트 날짜 | 나라 필터를 SQL WHERE로, 답변에 출처 링크 |
| 질문 이해 | LLM 1회로 (나라, 영어 검색어, 국적 의존 여부) 추출 | 문서는 영어·질문은 한국어 → BM25가 동작하려면 영어 검색어 필요, 다른 나라 문서 섞임 방지 |
| 보류 관문 | 국적 의존 질문 또는 문서에 없는 나라면 검색 전에 보류 | 영국 국민 기준 비자 규정을 한국 국민 규정처럼 답하는 것을 막음. 검색·답변 호출도 생략 |
| 검색 | 나라 필터 vector + BM25(소문자화·구두점 제거·복수형 정리) → RRF(c=60) | 기존 하이브리드와 같은 방식 |
| 답변 | 문서 근거만, [문서 N] 인용, 근거 없으면 answerable=false | 비자·운전면허 요건은 영국 국민 기준임을 명시 |

## 평가와 개선 기록 (2026-12)

평가셋은 직접 문서와 대조해 만든 50문항입니다(`travel_eval_cases.py`).
답해야 하는 질문 40개(두 나라 비교 4개 포함)와 답을 보류해야 하는 질문 10개
(문서에 없음 5, 한국 국민 기준 3, 없는 나라 2)로 이루어져 있습니다.

| 지표 | 개선 전 | 개선 후 |
|---|---|---|
| hybrid Recall@5 / MRR@5 | 0.925 / 0.808 | **1.000 / 0.908** |
| keyword Recall@5 / MRR@5 | 0.850 / 0.654 | **0.975 / 0.860** |
| vector Recall@5 / MRR@5 | 1.000 / 0.938 | 1.000 / 0.912 |
| 나라 추출 정확도 | 1.000 | 1.000 |
| 보류율 (보류해야 하는 10문항) | 0.70 | **1.00** |
| 오보류율 (답해야 하는 40문항) | 0.000 | 0.000 |
| `--abstain` 실행 시간 | 195초 | 59초 |

vector MRR의 차이는 검색 코드가 아니라 LLM이 만드는 영어 검색어가 실행마다 조금 달라져서 생기는 흔들림입니다.

### 무엇이 문제였고 어떻게 고쳤나

1. **BM25가 단어를 못 맞췄다.** `BM25Retriever` 기본 토크나이저는 공백으로만 잘라서
   검색어 `vapes`와 문서의 `vape,`를 다른 단어로 봤습니다. vector 1위 문서가 keyword에서는
   20위 밖이었고, RRF가 그 영향을 받아 hybrid 10위로 밀렸습니다.
   소문자화, 구두점 제거, 복수형 s 제거를 넣어 해결했습니다(`retrieval.py`의 `tokenize`).
2. **영국 국민 기준 문서로 한국 국민 질문에 답했다.** "한국 여권으로 베트남 무비자 며칠?"에
   영국 국민 기준 45일을 한국 국민 규정처럼 답했습니다. 프롬프트에 "영국 기준임을 밝혀라"라고
   써 두어도 3번 중 3번 무시됐습니다. 그래서 질문 이해 단계에서 비자, 무비자 기간,
   전자여행허가, 자국 대사관 질문을 가려내 외교부 해외안전여행을 안내하고 보류합니다.
   현지 법, 안전, 건강, 세관처럼 국적과 무관한 질문은 그대로 답합니다.
3. **없는 나라를 비슷한 이름의 나라로 답했다.** "엘도라도 왕국 비자"를 나라 필터 없이 전체에서
   검색해 엘살바도르 문서로 답했습니다. 나라 이름을 GOV.UK 목록에서 못 찾으면 바로 보류합니다.
4. **보류를 강하게 걸면 멀쩡한 질문도 막을 수 있다.** 그래서 오보류율을 함께 잽니다.
   실제로 국적 관문 첫 버전은 "일본에서 운전하려면?"과 "인니 입국 서류"를 잘못 보류했고(0.05),
   기준을 네 가지로 좁혀 0으로 되돌렸습니다.

### 해 보고 배운 것

- **유사도 임계값은 쓰지 않았습니다.** top-1 거리가 답해야 하는 질문은 0.19~0.62,
  문서에 없는 질문은 0.56~0.63으로 겹쳐서, 0.55로 자르면 정답 질문 2개가 잘못 보류됩니다.
  문서에 없는 질문은 답변 LLM이 이미 15번 중 15번 보류했습니다.
- **프롬프트는 길수록 좋은 것이 아닙니다.** 국적 판정 기준을 시스템 프롬프트에 길게 넣었더니
  나라 추출이 120번 중 7번 깨졌습니다. 기준을 필드 설명으로 옮기자 0번으로 돌아왔습니다.
- **temperature 0이어도 결과는 흔들립니다.** ESTA 문항 하나가 실행마다 달라져 보류율이
  0.70과 0.80을 오갔습니다. LLM 판단에 맡기지 않고 코드로 보류하게 바꾼 뒤 안정됐습니다.
- **평가는 병렬로.** OpenAI 호출 약 100번을 동시 8개로 보내 195초를 59초로 줄였고 수치는 같습니다.

### 한계

보류 문항이 10개뿐이라 보류율 1.00은 아직 약한 증거입니다. 여권 유효기간, 예방접종 증명처럼
국적 의존 여부가 애매한 경계 질문을 추가해야 합니다. 답변의 근거 일치도(faithfulness)는 아직 재지 않습니다.

출처 표기: Contains public sector information licensed under the Open Government Licence v3.0.
