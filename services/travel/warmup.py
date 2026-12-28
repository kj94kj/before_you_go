"""서버가 켜질 때, 첫 질문에서만 하던 준비를 뒤에서 미리 해 둡니다.

Render 무료 서버는 잠들었다 깨면 프로세스가 새로 뜨기 때문에, 아래 작업을 첫 질문이 떠안았습니다.
- documents: 문단 읽기. 키워드 검색(BM25)이 이 문단들을 씁니다. 빌드 때 나눠 둔 파일(data/travel_chunks.json)이 있으면 그것을 읽고,
  없으면 나라별 JSON(226개, 16MB)의 HTML을 여기서 나눕니다. 나누는 쪽은 느린 서버에서 가장 오래 걸립니다.
- store: 문서 DB(pgvector) 연결과 표 확인.
- files: 나라 목록, 외교부 데이터, 번역 파일 읽기.

별도 스레드에서 하므로 포트 열기와 /health 응답은 늦어지지 않습니다. OpenAI는 부르지 않습니다(비용 0).
준비가 끝나기 전에 질문이 오면 그 질문은 남은 준비가 끝나기를 기다립니다. 같은 작업을 두 번 하지 않습니다(once.py).
끄려면 환경변수 TRAVEL_WARMUP=off.
"""
import logging
import os
import threading
import time

from services.travel import country_names, mofa, parse, store, translation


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


# 짧은 것부터 합니다. 문단 나누기가 CPU를 오래 쓰므로 마지막에 둡니다.
STEPS = [("files", load_files), ("store", connect_store), ("documents", load_documents)]


def run() -> dict[str, float]:
    """준비를 차례로 합니다. 하나가 실패해도 나머지는 계속하고, 실패한 것은 첫 질문 때 원래대로 다시 시도됩니다."""
    timings = {}
    for name, step in STEPS:
        started = time.perf_counter()
        try:
            step()
        except Exception:
            logger.exception("travel warmup step failed: %s", name)
            continue
        timings[name] = time.perf_counter() - started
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
