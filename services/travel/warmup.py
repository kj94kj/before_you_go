"""서버가 켜질 때, 첫 질문에서만 하던 준비를 뒤에서 미리 해 둡니다.

Render 무료 서버는 잠들었다 깨면 프로세스가 새로 뜨기 때문에, 아래 작업을 첫 질문이 떠안았습니다.
- documents: 문단 읽기. 키워드 검색(BM25)이 이 문단들을 씁니다. 빌드 때 나눠 둔 파일(data/travel_chunks.json)이 있으면 그것을 읽고,
  없으면 나라별 JSON(226개, 16MB)의 HTML을 여기서 나눕니다. 나누는 쪽은 느린 서버에서 가장 오래 걸립니다.
- store: 문서 DB(pgvector) 연결과 표 확인.
- files: 나라 목록, 외교부 데이터, 번역 파일 읽기.
- embed, vector, keyword: 연습 검색 한 번. 위 준비가 끝나도 첫 검색만 유독 느렸습니다(Render에서 7.98초, 두 번째는 1.13초).
  질문을 벡터로 바꾸는 첫 호출, 문서 DB의 첫 검색, 키워드 검색 색인 만들기를 첫 질문 대신 여기서 치릅니다.

별도 스레드에서 하므로 포트 열기와 /health 응답은 늦어지지 않습니다.
OpenAI는 연습 검색의 임베딩만 두 번 부릅니다(합쳐서 몇 토큰, 100만 번 켜져도 1달러 미만). 답변용 LLM은 부르지 않습니다.
준비가 끝나기 전에 질문이 오면 그 질문은 남은 준비가 끝나기를 기다립니다. 같은 작업을 두 번 하지 않습니다(once.py).
끄려면 환경변수 TRAVEL_WARMUP=off.
"""
import logging
import os
import sys
import threading
import time
import traceback

from langsmith import tracing_context

from services.travel import country_names, mofa, parse, retrieval, store, translation


logger = logging.getLogger(__name__)


def enabled() -> bool:
    return os.getenv("TRAVEL_WARMUP", "on").strip().lower() != "off"


def load_files() -> None:
    parse.load_countries()
    for topic in mofa.DATASETS:
        mofa.load(topic)
    country_names.names_by_slug()
    country_names.display_names()
    translation.load()


def connect_store() -> None:
    store.get_travel_store()


def load_documents() -> None:
    parse.load_all_documents()


# 연습 검색에 쓰는 검색어와 나라. 결과는 쓰지 않으므로 무엇이든 괜찮습니다.
PRACTICE_QUERY = "crime"
PRACTICE_COUNTRY = "japan"


def embed_question() -> None:
    """질문을 벡터로 바꾸는 첫 호출. 토큰 사전을 읽고 OpenAI에 처음 연결합니다."""
    store.get_embeddings().embed_query(PRACTICE_QUERY)


def search_vectors() -> None:
    """문서 DB의 첫 검색. 실제 질문과 같은 길(나라 필터 + 벡터 색인)로 한 번 찾습니다."""
    retrieval.vector_search(PRACTICE_QUERY, PRACTICE_COUNTRY, k=5)


def search_keywords() -> None:
    """키워드 검색(BM25)의 첫 검색. 색인은 나라마다 따로라서 이 나라 것만 만들어집니다."""
    retrieval.keyword_search(PRACTICE_QUERY, PRACTICE_COUNTRY)


# 읽기 준비를 먼저 하고, 그것들을 쓰는 연습 검색을 뒤에 둡니다. 단계마다 걸린 시간이 로그에 따로 남습니다.
STEPS = [
    ("files", load_files),
    ("store", connect_store),
    ("documents", load_documents),
    ("embed", embed_question),
    ("vector", search_vectors),
    ("keyword", search_keywords),
]


# 한 단계를 기다리는 최대 시간. Render 무료 서버에서 가장 긴 단계가 3~4초라서 넉넉하게 잡았습니다.
STEP_TIMEOUT_SECONDS = 30


def run_step(name: str, step) -> float | None:
    """한 단계를 따로 스레드에서 돌리고 STEP_TIMEOUT_SECONDS 까지만 기다립니다.

    끝나면 걸린 시간을, 실패하면 None 을 돌려줍니다. 시간 안에 안 끝나면 어디서 멈췄는지 로그에 남기고 TimeoutError 를 냅니다.
    """
    result = {}

    def work():
        started = time.perf_counter()
        try:
            # 연습 검색은 LangSmith에 보내지 않습니다. 서버가 켜질 때마다 질문이 아닌 기록이 쌓이기 때문입니다.
            with tracing_context(enabled=False):
                step()
        except Exception:
            logger.exception("travel warmup step failed: %s", name)
            return
        result["seconds"] = time.perf_counter() - started

    thread = threading.Thread(target=work, name=f"travel-warmup-{name}", daemon=True)
    thread.start()
    thread.join(STEP_TIMEOUT_SECONDS)
    if thread.is_alive():
        frame = sys._current_frames().get(thread.ident)
        stack = "".join(traceback.format_stack(frame)) if frame else "(알 수 없음)"
        logger.warning("travel warmup step timed out: %s after %ss, stuck at:\n%s", name, STEP_TIMEOUT_SECONDS, stack)
        raise TimeoutError(name)
    return result.get("seconds")


def run() -> dict[str, float]:
    """준비를 차례로 합니다. 하나가 실패해도 나머지는 계속하고, 실패한 것은 첫 질문 때 원래대로 다시 시도됩니다.

    단계가 끝날 때마다 로그를 남깁니다. 한 단계가 멈추면 남은 단계는 하지 않습니다(같은 곳에서 또 멈출 수 있어서).
    """
    timings = {}
    for name, step in STEPS:
        try:
            seconds = run_step(name, step)
        except TimeoutError:
            break
        if seconds is None:
            continue
        timings[name] = seconds
        logger.info("travel warmup step done: %s=%.2fs", name, seconds)
    logger.info(
        "travel warmup %s",
        " ".join(f"{name}={seconds:.2f}s" for name, seconds in timings.items()) or "nothing done",
    )
    return timings


def start() -> threading.Thread | None:
    """준비를 뒤에서 시작하고 바로 돌아옵니다. 꺼져 있으면 아무것도 하지 않습니다."""
    if not enabled():
        return None
    thread = threading.Thread(target=run, name="travel-warmup", daemon=True)
    thread.start()
    return thread
