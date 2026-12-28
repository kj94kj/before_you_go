"""LangSmith 추적: 질문 하나가 추적 하나로 묶이고, 단계 이름이 기대한 모양으로 달리는지 확인합니다.

실제 LangSmith로는 아무것도 보내지 않습니다. 보내는 쪽(client)을 가짜로 바꿔서 만들어진 기록만 모읍니다.
"""
import asyncio
from unittest.mock import MagicMock

import pytest
from langchain_core.documents import Document
from langchain_core.runnables import RunnableLambda
from langsmith import Client, tracing_context, utils

from services.travel import generation, retrieval, tracing, warmup


def doc(chunk_id, text):
    return Document(
        page_content=f"Japan / Crime\n{text}",
        metadata={
            "chunk_id": chunk_id, "country": "Japan", "country_slug": "japan", "section": "Crime",
            "source": "https://www.gov.uk/foreign-travel-advice/japan", "updated_at": "2026-12-01",
        },
    )


DOCUMENTS = (doc("japan-1", "Crime levels are low."), doc("japan-2", "Pickpocketing happens in busy areas."))


class FakeEmbeddings:
    def embed_query(self, text):
        return [0.0] * 1536


class FakeStore:
    def similarity_search_by_vector(self, embedding, **kwargs):
        assert kwargs["filter"] == {"country_slug": "japan"}
        return list(DOCUMENTS)


class FakePlanChain:
    async def ainvoke(self, _):
        return retrieval.SearchPlan(
            countries=["Japan"], country_mentions=["일본"], specific_topic="crime", culture_overview=False,
            english_query="crime pickpocketing", question_type="other",
        )


async def fake_answer(_):
    yield "소매치기를 "
    yield "조심하세요. [1]"


@pytest.fixture
def fakes(monkeypatch):
    monkeypatch.setattr(retrieval, "plan_chain", FakePlanChain())
    monkeypatch.setattr(retrieval, "get_embeddings", lambda: FakeEmbeddings())
    monkeypatch.setattr(retrieval, "get_travel_store", lambda: FakeStore())
    monkeypatch.setattr(retrieval, "load_all_documents", lambda: DOCUMENTS)
    monkeypatch.setattr(generation, "text_chain", RunnableLambda(fake_answer).with_config(run_name="travel_generate"))
    retrieval.get_bm25.cache_clear()
    yield
    retrieval.get_bm25.cache_clear()


def collect(question="일본 소매치기 많아?"):
    async def run():
        return [item async for item in generation.stream(question, [], country="japan")]
    return asyncio.run(run())


def recorded_runs(client):
    """가짜 client 가 받은 기록을 {id: 기록} 으로. 시작할 때의 값에 끝날 때의 값을 덮어씁니다."""
    runs = {}
    for call in client.create_run.call_args_list:
        runs[str(call.kwargs["id"])] = dict(call.kwargs)
    for call in client.update_run.call_args_list:
        run_id = str(call.kwargs.get("run_id") or call.args[0])
        runs.setdefault(run_id, {}).update({key: value for key, value in call.kwargs.items() if value is not None})
    return runs


def test_one_question_becomes_one_trace_with_named_steps(fakes):
    client = MagicMock(spec=Client)
    with tracing_context(enabled=True, client=client):
        events = collect()

    assert events[-1]["data"]["outcome"] == "answer"
    runs = recorded_runs(client)
    by_name = {run["name"]: run for run in runs.values()}

    def parent_of(name):
        parent_id = by_name[name].get("parent_run_id")
        return runs[str(parent_id)]["name"] if parent_id else None

    # 맨 위는 하나뿐이고, 나머지는 모두 그 추적 안에 들어 있습니다.
    assert [run["name"] for run in runs.values() if not run.get("parent_run_id")] == ["travel_chat_stream"]
    assert len({str(run["trace_id"]) for run in runs.values()}) == 1

    assert parent_of("travel_prepare") == "travel_chat_stream"
    assert parent_of("travel_plan") == "travel_prepare"
    # 검색은 다른 스레드에서 돌지만 같은 추적에 달립니다. 벡터 검색은 임베딩과 DB 검색으로 나뉘어 보입니다.
    assert parent_of("travel_retrieve") == "travel_prepare"
    for step in ("travel_embed", "travel_vector_search", "travel_keyword_search"):
        assert parent_of(step) == "travel_retrieve"
    # 키워드 색인은 그 나라를 처음 찾을 때만 만들어집니다.
    assert parent_of("travel_bm25_index") == "travel_keyword_search"
    assert parent_of("travel_generate") == "travel_chat_stream"

    # 임베딩 숫자 1536개와 문단 본문 20개는 보내지 않고 요약만 남깁니다.
    assert by_name["travel_embed"]["outputs"] == {"dimensions": 1536}
    assert "embedding" not in by_name["travel_vector_search"]["inputs"]
    assert by_name["travel_vector_search"]["outputs"]["count"] == 2
    # 맨 위 기록에는 이벤트 전체 대신 결과와 답변 글, 단계별 시간이 남습니다.
    top = by_name["travel_chat_stream"]
    assert top["outputs"]["outcome"] == "answer"
    assert top["outputs"]["answer"] == "소매치기를 조심하세요. [1]"
    metadata = top["extra"]["metadata"]
    assert metadata["outcome"] == "answer"
    assert {"seconds_plan", "seconds_search", "seconds_generate", "seconds_total"} <= set(metadata)


def test_nothing_is_sent_when_tracing_is_off(fakes):
    client = MagicMock(spec=Client)
    with tracing_context(enabled=False, client=client):
        events = collect()

    assert events[-1]["data"]["outcome"] == "answer"
    assert not client.create_run.called and not client.update_run.called


def test_warmup_steps_are_not_traced():
    seen = []
    with tracing_context(enabled=True, client=MagicMock(spec=Client)):
        warmup.run_step("check", lambda: seen.append(utils.tracing_is_enabled()))
    assert seen == [False]


def forget_env():
    utils.get_env_var.cache_clear()
    utils.get_tracer_project.cache_clear()


@pytest.mark.parametrize("env, expected", [
    ({}, {"enabled": False, "project": None, "has_key": False}),
    ({"LANGSMITH_TRACING": "false", "LANGSMITH_API_KEY": "k"}, {"enabled": False, "project": None, "has_key": True}),
    ({"LANGSMITH_TRACING": "true", "LANGSMITH_API_KEY": "k"}, {"enabled": True, "project": "default", "has_key": True}),
    ({"LANGSMITH_TRACING": "true", "LANGSMITH_API_KEY": "k", "LANGSMITH_PROJECT": "before-you-go"},
     {"enabled": True, "project": "before-you-go", "has_key": True}),
    ({"LANGSMITH_TRACING": "true"}, {"enabled": True, "project": "default", "has_key": False}),
])
def test_tracing_is_on_only_when_env_says_so(monkeypatch, env, expected):
    for name in ("TRACING", "TRACING_V2", "API_KEY", "PROJECT", "SESSION"):
        for prefix in ("LANGSMITH_", "LANGCHAIN_"):
            monkeypatch.delenv(prefix + name, raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    # langsmith 는 환경변수를 한 번 읽으면 기억해 두므로, 바꾼 값이 보이게 기억을 지웁니다.
    forget_env()
    try:
        assert tracing.status() == expected
    finally:
        monkeypatch.undo()
        forget_env()
