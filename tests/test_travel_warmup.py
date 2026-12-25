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


def test_warmup_continues_after_a_failed_step(monkeypatch):
    done = []

    def broken():
        raise RuntimeError("연결 실패")

    monkeypatch.setattr(warmup, "STEPS", [("store", broken), ("documents", lambda: done.append("documents"))])

    timings = warmup.run()

    assert done == ["documents"]
    assert list(timings) == ["documents"]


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
