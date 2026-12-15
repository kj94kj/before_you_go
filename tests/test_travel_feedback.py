"""질문 로그(travel_qa_log), 👍/👎, review_feedback.py"""
import ast
import asyncio
import json
import time
import uuid
from unittest.mock import AsyncMock, patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import select

import review_feedback
from database import Base
from models.travel_qa_log import TravelQaLog
from routers import travel
from schemas.travel import TravelRequest
from services.travel import generation, qa_log

app = FastAPI()
app.include_router(travel.router)
client = TestClient(app)

SOURCES = [
    {"number": 1, "country": "Japan", "section": "Laws", "url": "https://www.gov.uk/a", "content": "긴 본문"},
    {"number": 2, "country": "Japan", "section": "Health", "url": "https://www.gov.uk/b", "content": "긴 본문"},
]
SEARCH = {"event": "search", "data": {"countries": ["japan"], "source": "fcdo"}}


@pytest.fixture(autouse=True)
def log_table(log_engine):
    Base.metadata.create_all(bind=log_engine)


def logs():
    with qa_log.SessionLocal() as db:
        return list(db.scalars(select(TravelQaLog)))


def done(outcome, citations=()):
    return {"event": "done", "data": {"outcome": outcome, "source": "fcdo", "citations": list(citations), "license": ""}}


def ask(events, question="일본에서 운전해도 돼?", **body):
    async def fake_stream(*_):
        for event in events:
            if isinstance(event, Exception):
                raise event
            yield event

    with patch.object(generation, "stream", fake_stream):
        response = client.post("/travel/chat/stream", json={"question": question, **body})
    return response.text


def log_id_of(text):
    return json.loads(text.strip().split("data: ")[-1])["log_id"]


ANSWER = [
    SEARCH,
    {"event": "sources", "data": SOURCES},
    {"event": "delta", "data": {"content": "국제면허가 "}},
    {"event": "delta", "data": {"content": "필요합니다 [1]"}},
    done("answer", [1]),
]
ABSTAIN = [
    SEARCH,
    {"event": "sources", "data": SOURCES},
    {"event": "delta", "data": {"content": "쓰다 만 글"}},
    {"event": "abstain", "data": {"message": "적힌 내용이 없어요."}},
    done("abstain"),
]


def test_answer_is_logged_with_sources_and_input_type():
    text = ask(ANSWER, input_type="suggested")

    [log] = logs()
    assert log_id_of(text) == str(log.id)
    assert (log.question, log.answer) == ("일본에서 운전해도 돼?", "국제면허가 필요합니다 [1]")
    assert (log.countries, log.source, log.outcome, log.input_type) == (["japan"], "fcdo", "answer", "suggested")
    assert [(source["url"], source["cited"]) for source in log.sources] == [
        ("https://www.gov.uk/a", True), ("https://www.gov.uk/b", False),
    ]
    assert "content" not in log.sources[0]
    assert log.created_at is not None and log.rating is None


def test_abstain_logs_the_message_the_user_saw():
    ask(ABSTAIN)

    [log] = logs()
    assert (log.outcome, log.answer, log.input_type) == ("abstain", "적힌 내용이 없어요.", "typed")


def test_error_is_logged():
    assert "event: error" in ask([SEARCH, RuntimeError("boom")])
    assert [log.outcome for log in logs()] == ["error"]


def test_stopped_answer_is_logged():
    """화면에서 "중지"를 누르면 서버 쪽 스트림이 중간에 취소됩니다."""
    async def slow_stream(*_):
        yield SEARCH
        yield {"event": "delta", "data": {"content": "쓰다 만"}}
        await asyncio.sleep(30)

    async def run():
        with patch.object(generation, "stream", slow_stream):
            response = await travel.chat_stream(TravelRequest(question="질문"))

            async def read():
                async for _ in response.body_iterator:
                    pass

            task = asyncio.create_task(read())
            await asyncio.sleep(0.05)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task

    asyncio.run(run())
    for _ in range(20):
        if logs():
            break
        time.sleep(0.05)
    assert [(log.outcome, log.answer) for log in logs()] == [("stopped", "쓰다 만")]


def test_non_stream_chat_is_logged():
    result = {
        "answer": "어느 나라인지 알려 주세요", "answerable": False, "citations": [], "sources": [],
        "search": {"countries": [], "source": "fcdo", "outcome": "clarify"},
    }
    with patch.object(generation, "ask", new=AsyncMock(return_value=result)):
        response = client.post("/travel/chat", json={"question": "술 마셔도 돼?"})

    [log] = logs()
    assert response.json()["log_id"] == str(log.id)
    assert log.outcome == "clarify"


def test_feedback_is_saved_and_reason_only_for_down():
    log_id = log_id_of(ask(ANSWER))

    body = {"log_id": log_id, "rating": "down", "reason": "wrong", "comment": " 요즘은 달라요 "}
    assert client.post("/travel/feedback", json=body).status_code == 204
    [log] = logs()
    assert (log.rating, log.reason, log.comment) == ("down", "wrong", "요즘은 달라요")

    # 👍로 바꾸면 이유는 지웁니다.
    assert client.post("/travel/feedback", json={**body, "rating": "up"}).status_code == 204
    [log] = logs()
    assert (log.rating, log.reason, log.comment) == ("up", None, None)


def test_feedback_rejects_unknown_log_and_values():
    body = {"log_id": str(uuid.uuid4()), "rating": "down"}
    assert client.post("/travel/feedback", json=body).status_code == 404
    assert client.post("/travel/feedback", json={**body, "rating": "soso"}).status_code == 422
    assert client.post("/travel/feedback", json={**body, "comment": "가" * 501}).status_code == 422


def test_review_prints_down_and_typed_abstain_as_eval_cases(monkeypatch, capsys):
    monkeypatch.setattr(review_feedback, "SessionLocal", qa_log.SessionLocal)
    monkeypatch.setattr(review_feedback, "named_in", lambda question, slug: "일본" in question)

    ask(ANSWER, question="👎 없는 답")
    ask(ABSTAIN, question="추천 질문의 보류", input_type="suggested")
    ask(ABSTAIN, question='일본 "지하철" 요금?')
    ask(ABSTAIN, question='일본 "지하철" 요금?')
    down = log_id_of(ask(ANSWER, question="그럼 운전은?", input_type="suggested"))
    client.post("/travel/feedback", json={
        "log_id": down, "rating": "down", "reason": "incomplete", "comment": "첫 줄\nimport os",
    })

    review_feedback.main()
    output = capsys.readouterr().out

    # 그대로 붙여 넣을 수 있는 파이썬이어야 합니다(의견의 줄바꿈도 주석 안에 남아야 함).
    cases = ast.literal_eval(f"[{output}]")
    assert sorted(cases) == sorted([
        ('일본 "지하철" 요금?', {"japan": []}),
        ("그럼 운전은?", {"japan": []}),
    ])
    assert "2번" in output and "👎 부족함" in output
    assert "https://www.gov.uk/a" in output and "https://www.gov.uk/b" not in output
    assert output.count("FOLLOWUP_CASES") == 1
