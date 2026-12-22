"""요청 수 제한, 하루 비용 상한, 단계별 소요 시간 로그 (services/travel/limits.py)"""
import asyncio
import logging
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

from database import Base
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


def ask():
    with patch("routers.travel.generation.ask", new_callable=AsyncMock, return_value=RESULT):
        return client.post("/travel/chat", json={"question": "일본에서 운전해도 돼?"})


def test_rate_limit_per_minute(monkeypatch):
    monkeypatch.setenv("RATE_LIMIT_PER_MINUTE", "2")

    assert ask().status_code == 200
    assert ask().status_code == 200
    blocked = ask()

    assert blocked.status_code == 429
    assert blocked.json()["detail"] == limits.TOO_MANY_MINUTE


def test_rate_limit_counts_each_ip_separately(monkeypatch):
    monkeypatch.setenv("RATE_LIMIT_PER_MINUTE", "1")

    limits.check_rate("1.1.1.1", now=1000)
    limits.check_rate("2.2.2.2", now=1000)
    with pytest.raises(HTTPException):
        limits.check_rate("1.1.1.1", now=1010)
    # 1분이 지나면 다시 보낼 수 있습니다.
    limits.check_rate("1.1.1.1", now=1061)


def test_rate_limit_per_day(monkeypatch):
    monkeypatch.setenv("RATE_LIMIT_PER_DAY", "2")

    limits.check_rate("1.1.1.1", now=1000)
    limits.check_rate("1.1.1.1", now=5000)
    with pytest.raises(HTTPException) as error:
        limits.check_rate("1.1.1.1", now=9000)
    assert error.value.detail == limits.TOO_MANY_DAY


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


def test_guide_and_feedback_are_not_limited(monkeypatch):
    monkeypatch.setenv("RATE_LIMIT_PER_MINUTE", "1")
    assert ask().status_code == 200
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
