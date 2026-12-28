"""질문 수 제한(브라우저 ID, IP, 전체), 개발 모드, 하루 비용 상한, 단계별 소요 시간 로그 (services/travel/limits.py)"""
import asyncio
import logging
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

from database import Base
from models.travel_rate import TravelRateCount
from models.travel_usage import TravelUsageDaily
from routers import travel
from services.travel import generation, limits

app = FastAPI()
app.include_router(travel.router)
client = TestClient(app)

RESULT = {"answer": "답", "answerable": True, "citations": [], "sources": [], "search": {}, "license": ""}


@pytest.fixture(autouse=True)
def usage_table(log_engine):
    Base.metadata.create_all(bind=log_engine)


def ask(visitor=None, ip="1.1.1.1", dev_key=None):
    headers = {"x-forwarded-for": ip}
    if visitor:
        headers["x-visitor-id"] = visitor
    if dev_key:
        headers["x-dev-key"] = dev_key
    with patch("routers.travel.generation.ask", new_callable=AsyncMock, return_value=RESULT):
        return client.post("/travel/chat", json={"question": "일본에서 운전해도 돼?"}, headers=headers)


def new_visitor(ip="1.1.1.1", **kwargs):
    return client.post("/travel/visitor", headers={"x-forwarded-for": ip}, **kwargs)


@pytest.fixture
def limited(monkeypatch):
    """질문 수 제한을 켭니다(conftest에서는 꺼 둡니다)."""
    monkeypatch.setenv("RATE_LIMIT_ENABLED", "true")
    monkeypatch.setenv("VISITOR_SECRET", "test-secret")


def test_question_needs_a_signed_visitor_id(limited):
    assert ask().status_code == 401
    assert ask().json()["detail"] == limits.VISITOR_REQUIRED
    # 지어낸 ID나 서명을 바꾼 ID는 받지 않습니다.
    assert ask(visitor="a" * 32 + "." + "b" * 32).status_code == 401

    token = new_visitor().json()["visitor_id"]
    assert ask(visitor=token).status_code == 200


def test_visitor_limit_per_hour(limited, monkeypatch):
    monkeypatch.setenv("RATE_LIMIT_VISITOR_PER_HOUR", "2")
    mine = new_visitor().json()["visitor_id"]
    other = new_visitor().json()["visitor_id"]

    assert ask(mine).status_code == 200
    assert ask(mine).status_code == 200
    blocked = ask(mine)

    assert blocked.status_code == 429
    assert blocked.json()["detail"] == limits.TOO_MANY_HOUR
    # 같은 IP의 다른 사람은 그대로 쓸 수 있습니다.
    assert ask(other).status_code == 200
    # 시간이 바뀌면 다시 보낼 수 있습니다.
    monkeypatch.setattr(limits, "hour_period", lambda: "h2099010100")
    assert ask(mine).status_code == 200


def test_visitor_limit_per_day(limited, monkeypatch):
    monkeypatch.setenv("RATE_LIMIT_VISITOR_PER_DAY", "2")
    mine = new_visitor().json()["visitor_id"]

    assert ask(mine).status_code == 200
    # 시간이 바뀌어도 하루 횟수는 이어집니다.
    monkeypatch.setattr(limits, "hour_period", lambda: "h2099010100")
    assert ask(mine).status_code == 200
    blocked = ask(mine)

    assert blocked.status_code == 429
    assert blocked.json()["detail"] == limits.TOO_MANY_DAY


def test_ip_limit_counts_every_visitor_on_that_ip(limited, monkeypatch):
    monkeypatch.setenv("RATE_LIMIT_IP_PER_HOUR", "2")
    first = new_visitor().json()["visitor_id"]
    second = new_visitor().json()["visitor_id"]
    third = new_visitor().json()["visitor_id"]

    assert ask(first).status_code == 200
    assert ask(second).status_code == 200
    blocked = ask(third)

    assert blocked.status_code == 429
    assert blocked.json()["detail"] == limits.TOO_MANY_IP
    assert ask(third, ip="2.2.2.2").status_code == 200


def test_total_limit_per_day(limited, monkeypatch):
    monkeypatch.setenv("RATE_LIMIT_TOTAL_PER_DAY", "2")

    assert ask(new_visitor("1.1.1.1").json()["visitor_id"], ip="1.1.1.1").status_code == 200
    assert ask(new_visitor("2.2.2.2").json()["visitor_id"], ip="2.2.2.2").status_code == 200
    blocked = ask(new_visitor("3.3.3.3").json()["visitor_id"], ip="3.3.3.3")

    assert blocked.status_code == 429
    assert blocked.json()["detail"] == limits.BUDGET_EXCEEDED


def test_blocked_question_is_not_counted(limited, monkeypatch):
    monkeypatch.setenv("RATE_LIMIT_VISITOR_PER_HOUR", "1")
    mine = new_visitor().json()["visitor_id"]
    assert ask(mine).status_code == 200
    assert ask(mine).status_code == 429

    with limits.SessionLocal() as db:
        counts = {(row.key[:2], row.period[0]): row.count for row in db.query(TravelRateCount)}
    assert counts[("v:", "h")] == 1
    assert counts[("ip", "h")] == 1
    assert counts[("al", "d")] == 1


def test_new_visitor_ids_are_limited_per_ip(limited, monkeypatch):
    """저장된 ID를 지우고 새로 받는 우회를 막습니다."""
    monkeypatch.setenv("RATE_LIMIT_NEW_ID_PER_HOUR", "2")

    assert new_visitor().status_code == 200
    kept = new_visitor().json()["visitor_id"]
    blocked = new_visitor()

    assert blocked.status_code == 429
    assert blocked.json()["detail"] == limits.TOO_MANY_NEW_IDS
    assert new_visitor(ip="2.2.2.2").status_code == 200
    # 이미 가진 ID를 보내면 새로 만들지 않고 그대로 돌려줍니다.
    again = client.post("/travel/visitor", headers={"x-forwarded-for": "1.1.1.1", "x-visitor-id": kept})
    assert again.json()["visitor_id"] == kept


def test_human_check_when_turnstile_is_on(limited, monkeypatch):
    monkeypatch.setenv("TURNSTILE_SECRET_KEY", "turnstile-secret")

    assert new_visitor().status_code == 403

    with patch.object(limits.httpx, "post") as post:
        post.return_value.json.return_value = {"success": True}
        passed = new_visitor(json={"turnstile_token": "from-browser"})
        post.return_value.json.return_value = {"success": False}
        failed = new_visitor(json={"turnstile_token": "bad"})

    assert passed.status_code == 200
    assert post.call_args_list[0].kwargs["data"] == {
        "secret": "turnstile-secret", "response": "from-browser", "remoteip": "1.1.1.1",
    }
    assert failed.status_code == 403
    assert failed.json()["detail"] == limits.HUMAN_CHECK_FAILED


def test_human_check_retries_once_when_cloudflare_is_unreachable(limited, monkeypatch):
    monkeypatch.setenv("TURNSTILE_SECRET_KEY", "turnstile-secret")
    answer = Mock()
    answer.json.return_value = {"success": True}

    # 서버가 막 깨어난 직후처럼 확인 요청이 한 번 끊겨도, 다시 해서 통과시킵니다.
    with patch.object(limits.httpx, "post", side_effect=[TimeoutError(), answer]) as post:
        passed = new_visitor(json={"turnstile_token": "from-browser"})
    with patch.object(limits.httpx, "post", side_effect=TimeoutError()):
        failed = new_visitor(json={"turnstile_token": "from-browser"})

    assert passed.status_code == 200
    assert post.call_count == 2
    assert failed.status_code == 403


def test_switch_off_removes_question_limits(monkeypatch):
    """개발용: RATE_LIMIT_ENABLED=false면 ID 없이도, 몇 번이든 보낼 수 있습니다."""
    monkeypatch.setenv("RATE_LIMIT_VISITOR_PER_HOUR", "1")
    assert ask().status_code == 200
    assert ask().status_code == 200


def test_dev_key_skips_question_limits(limited, monkeypatch):
    monkeypatch.setenv("DEV_BYPASS_KEY", "only-me")
    monkeypatch.setenv("RATE_LIMIT_VISITOR_PER_HOUR", "1")
    monkeypatch.setenv("RATE_LIMIT_NEW_ID_PER_HOUR", "1")

    assert ask(dev_key="only-me").status_code == 200
    assert ask(dev_key="only-me").status_code == 200
    assert ask(dev_key="wrong").status_code == 401
    assert new_visitor().status_code == 200
    assert client.post("/travel/visitor", headers={"x-forwarded-for": "1.1.1.1", "x-dev-key": "only-me"}).status_code == 200


def test_cost_limit_still_applies_in_dev_mode(limited, monkeypatch):
    """개발 모드(스위치 끔, 개발자 키)에서도 하루 비용 상한은 지킵니다."""
    monkeypatch.setenv("DEV_BYPASS_KEY", "only-me")
    monkeypatch.setenv("DAILY_COST_LIMIT_USD", "0.001")
    limits.add_usage(8000, 1000)

    assert ask(dev_key="only-me").status_code == 429
    monkeypatch.setenv("RATE_LIMIT_ENABLED", "false")
    assert ask().status_code == 429


def test_client_ip_reads_forwarded_header():
    request = SimpleNamespace(headers={"x-forwarded-for": "9.9.9.9, 10.0.0.1"}, client=None)
    assert limits.client_ip(request) == "9.9.9.9"


def test_usage_is_added_up_and_blocks_over_the_limit(monkeypatch):
    monkeypatch.setenv("DAILY_COST_LIMIT_USD", "0.001")

    # 입력 4000, 출력 500 토큰 = 0.0006 + 0.0003 = 0.0009달러
    limits.add_usage(4000, 500)
    assert limits.spent_today() == pytest.approx(0.0009)
    assert ask().status_code == 200

    limits.add_usage(4000, 500)
    blocked = ask()

    assert blocked.status_code == 429
    assert blocked.json()["detail"] == limits.BUDGET_EXCEEDED
    with limits.SessionLocal() as db:
        row = db.get(TravelUsageDaily, limits.today())
        assert (row.llm_calls, row.input_tokens, row.output_tokens) == (2, 8000, 1000)


def test_guide_and_feedback_are_not_limited(limited):
    assert client.get("/travel/guide").status_code == 200
    assert client.get("/travel/guide").status_code == 200


def test_tracker_reads_token_counts_from_llm_response():
    message = SimpleNamespace(usage_metadata={"input_tokens": 120, "output_tokens": 30})
    response = SimpleNamespace(generations=[[SimpleNamespace(message=message)]])

    with patch.object(limits._writer, "submit") as submit:
        limits.UsageTracker().on_llm_end(response)

    submit.assert_called_once_with(limits.add_usage, 120, 30)


def test_stream_logs_how_long_each_step_took(caplog):
    class FakeChain:
        async def astream(self, _):
            yield "운전할 수 있어요 [1]"

    async def fake_prepare(*_):
        # 실제 prepare가 채우는 자리
        generation._timings.get().update(plan=0.5, search=0.25)
        document = SimpleNamespace(
            page_content="본문",
            metadata={"country": "Japan", "country_slug": "japan", "section": "Driving", "source": "https://www.gov.uk/a"},
        )
        return [document], "없음", {"source": "fcdo", "outcome": "answer"}, generation.NO_ANSWER, None

    async def run():
        return [item async for item in generation.stream("일본에서 운전해도 돼?", [])]

    with patch.object(generation, "prepare", new=fake_prepare), \
            patch.object(generation, "text_chain", FakeChain()), \
            caplog.at_level(logging.INFO, logger="services.travel.generation"):
        events = asyncio.run(run())

    assert events[-1]["event"] == "done"
    line = next(record.getMessage() for record in caplog.records if "travel timing" in record.getMessage())
    for part in ("plan=0.50s", "search=0.25s", "first_token=", "generate=", "total=", "outcome=answer"):
        assert part in line
