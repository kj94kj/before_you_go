import threading
import time

import pytest

from services.travel import warmup
from services.travel.once import once


def test_once_builds_one_value_when_calls_overlap():
    calls = []

    @once
    def build():
        calls.append(1)
        time.sleep(0.05)
        return object()

    results = []
    threads = [threading.Thread(target=lambda: results.append(build())) for _ in range(5)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    # 서버 시작 때의 준비와 첫 질문이 겹쳐도 한 번만 만들고, 모두 같은 값을 받습니다.
    assert len(calls) == 1
    assert len(set(map(id, results))) == 1


def test_once_retries_after_failure():
    calls = []

    @once
    def build():
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError("DB가 아직 안 켜짐")
        return "ok"

    with pytest.raises(RuntimeError):
        build()
    assert build() == "ok"
    assert build() == "ok" and len(calls) == 2


def test_warmup_does_a_practice_search_after_loading(monkeypatch):
    calls = []

    class FakeEmbeddings:
        def embed_query(self, text):
            calls.append(("embed", text))

    monkeypatch.setattr(warmup, "load_files", lambda: calls.append("files"))
    monkeypatch.setattr(warmup.store, "get_travel_store", lambda: calls.append("store"))
    monkeypatch.setattr(warmup.parse, "load_all_documents", lambda: calls.append("documents"))
    monkeypatch.setattr(warmup.store, "get_embeddings", lambda: FakeEmbeddings())
    monkeypatch.setattr(warmup.retrieval, "vector_search", lambda query, slug, k: calls.append(("vector", query, slug)))
    monkeypatch.setattr(warmup.retrieval, "keyword_search", lambda query, slug: calls.append(("keyword", query, slug)))
    monkeypatch.setattr(warmup, "STEPS", [
        ("files", warmup.load_files), ("store", warmup.connect_store), ("documents", warmup.load_documents),
        ("embed", warmup.embed_question), ("vector", warmup.search_vectors), ("keyword", warmup.search_keywords),
    ])

    timings = warmup.run()

    # 읽기 준비가 끝난 뒤에, 실제 질문과 같은 길로 한 번 검색합니다. 답변용 LLM은 부르지 않습니다.
    assert calls == [
        "files", "store", "documents",
        ("embed", "crime"), ("vector", "crime", "japan"), ("keyword", "crime", "japan"),
    ]
    assert list(timings) == ["files", "store", "documents", "embed", "vector", "keyword"]


def test_warmup_continues_after_a_failed_step(monkeypatch):
    done = []

    def broken():
        raise RuntimeError("연결 실패")

    monkeypatch.setattr(warmup, "STEPS", [("store", broken), ("documents", lambda: done.append("documents"))])

    timings = warmup.run()

    assert done == ["documents"]
    assert list(timings) == ["documents"]


def test_warmup_gives_up_on_a_stuck_step_and_says_where(monkeypatch, caplog):
    release = threading.Event()
    done = []

    def stuck():
        release.wait()

    monkeypatch.setattr(warmup, "STEP_TIMEOUT_SECONDS", 0.05)
    monkeypatch.setattr(warmup, "STEPS", [
        ("files", lambda: done.append("files")), ("embed", stuck), ("vector", lambda: done.append("vector")),
    ])

    with caplog.at_level("INFO", logger="services.travel.warmup"):
        timings = warmup.run()
    release.set()

    # 멈춘 단계를 끝없이 기다리지 않고, 끝난 단계까지만 기록합니다. 남은 단계는 하지 않습니다.
    assert done == ["files"]
    assert list(timings) == ["files"]
    # 단계가 끝날 때마다, 그리고 멈췄을 때 멈춘 위치(stuck 함수)가 로그에 남습니다.
    assert "travel warmup step done: files=" in caplog.text
    assert "travel warmup step timed out: embed" in caplog.text
    assert "release.wait()" in caplog.text


def test_warmup_runs_in_background_and_can_be_turned_off(monkeypatch):
    release = threading.Event()
    monkeypatch.setattr(warmup, "STEPS", [("documents", release.wait)])

    monkeypatch.setenv("TRAVEL_WARMUP", "off")
    assert warmup.start() is None

    monkeypatch.setenv("TRAVEL_WARMUP", "on")
    thread = warmup.start()
    # 준비가 끝나지 않았는데도 start 는 바로 돌아옵니다. 서버가 포트를 여는 것을 막지 않습니다.
    assert thread.is_alive()
    release.set()
    thread.join(timeout=2)
    assert not thread.is_alive()
