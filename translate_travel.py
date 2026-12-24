"""담배·술·마약 문단을 한국어로 미리 번역해 data/translations/travel_ko.json 에 저장합니다.

사용법
python translate_travel.py --count           # 대상 문단 수만 셉니다 (비용 없음)
python translate_travel.py                   # 아직 번역이 없거나 원문이 바뀐 문단만 번역
python translate_travel.py japan singapore   # 일부 나라만

- 번역은 gpt-4o-mini 가 하고, 자동 검사(services/travel/translation.problems)에 걸린 문단과
  'not A-ing or B-ing' 문장이 든 문단만 gpt-4o 로 다시 번역합니다.
- 다시 번역해도 검사에 걸리면 저장하지 않습니다. 그 문단은 지금처럼 영어 원문이 LLM에 넘어갑니다.
- 이미 번역했고 원문이 그대로인 문단은 건너뜁니다. 예상 비용이 COST_LIMIT_USD 를 넘으면 멈춥니다.
"""
import json
import re
import sys
import threading
from concurrent.futures import ThreadPoolExecutor

from dotenv import load_dotenv

load_dotenv()

from langchain_openai import ChatOpenAI  # noqa: E402

from services.travel import translation  # noqa: E402
from services.travel.guide import ALCOHOL_WORDS, TOBACCO_WORDS  # noqa: E402
from services.travel.parse import load_all_documents  # noqa: E402
from services.travel.retrieval import on_topic  # noqa: E402

DRUG_WORDS = re.compile(r"drug|cannabis|narcotic|marijuana", re.IGNORECASE)
TOPICS = {"tobacco": TOBACCO_WORDS, "alcohol": ALCOHOL_WORDS, "drugs": DRUG_WORDS}

FIRST_MODEL = "gpt-4o-mini"
RETRY_MODEL = "gpt-4o"
# 100만 토큰당 달러 (입력, 출력)
PRICES = {FIRST_MODEL: (0.15, 0.60), RETRY_MODEL: (2.50, 10.00)}
COST_LIMIT_USD = 0.80
WORKERS = 8

_lock = threading.Lock()
_cost = {"usd": 0.0, "calls": {FIRST_MODEL: 0, RETRY_MODEL: 0}}


def targets(only: list[str]) -> list:
    return [
        doc for doc in load_all_documents()
        if (not only or doc.metadata["country_slug"] in only)
        and any(on_topic(words, doc) for words in TOPICS.values())
    ]


def translate(model: str, english: str) -> str:
    message = ChatOpenAI(model=model, temperature=0).invoke([("system", translation.PROMPT), ("human", english)])
    usage = message.usage_metadata or {}
    price_in, price_out = PRICES[model]
    with _lock:
        _cost["usd"] += usage.get("input_tokens", 0) * price_in / 1e6 + usage.get("output_tokens", 0) * price_out / 1e6
        _cost["calls"][model] += 1
    return message.content.strip()


def over_budget() -> bool:
    with _lock:
        return _cost["usd"] >= COST_LIMIT_USD


def translate_document(doc) -> dict | None:
    """저장할 항목. 검사를 통과한 번역이 없으면 problems 만 담아 돌려줍니다 (ko 없음)."""
    if over_budget():
        return None
    english = translation.body_of(doc.page_content)
    ambiguous = bool(translation.AMBIGUOUS_NOT_OR.search(english))
    model = RETRY_MODEL if ambiguous else FIRST_MODEL
    korean = translate(model, english)
    found = translation.problems(english, korean)
    if found and model == FIRST_MODEL:
        model = RETRY_MODEL
        korean = translate(model, english)
        found = translation.problems(english, korean)
    item = {
        "country_slug": doc.metadata["country_slug"],
        "section": doc.metadata["section"],
        "source_hash": translation.source_hash(doc.page_content),
        "model": model,
    }
    if found:
        return {**item, "problems": found, "rejected": korean}
    return {**item, "ko": korean}


def main():
    arguments = [arg for arg in sys.argv[1:] if not arg.startswith("--")]
    documents = targets(arguments)
    saved = dict(translation.load())
    todo = [
        doc for doc in documents
        if saved.get(doc.metadata["chunk_id"], {}).get("source_hash") != translation.source_hash(doc.page_content)
        or "ko" not in saved[doc.metadata["chunk_id"]]
    ]
    countries = {doc.metadata["country_slug"] for doc in documents}
    print(f"대상 문단 {len(documents)}개 ({len(countries)}개국), 번역할 문단 {len(todo)}개")
    if "--count" in sys.argv:
        return

    with ThreadPoolExecutor(WORKERS) as pool:
        results = list(pool.map(translate_document, todo))

    stored = rejected = skipped = 0
    for doc, item in zip(todo, results):
        if item is None:
            skipped += 1
            continue
        saved[doc.metadata["chunk_id"]] = item
        if "ko" in item:
            stored += 1
        else:
            rejected += 1

    translation.FILE.parent.mkdir(parents=True, exist_ok=True)
    translation.FILE.write_text(json.dumps(saved, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"저장 {stored}개, 검사에 걸려 저장하지 않음 {rejected}개, 비용 상한으로 건너뜀 {skipped}개")
    print(f"호출: {_cost['calls']}, 예상 비용 ${_cost['usd']:.4f}")


if __name__ == "__main__":
    main()
