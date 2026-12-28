import pytest
from unittest.mock import AsyncMock, patch

from fastapi import FastAPI
from fastapi.testclient import TestClient
from langchain_core.documents import Document

from routers import travel
from services.travel import generation, mofa, retrieval
from services.travel.parse import parse_country, split_sections


SAMPLE = {
    "title": "Singapore",
    "base_path": "/foreign-travel-advice/singapore",
    "public_updated_at": "2026-11-01T10:00:00Z",
    "details": {
        "parts": [
            {
                "slug": "safety-and-security",
                "title": "Safety and security",
                "body": (
                    "<h2 id='crime'>Crime</h2><p>Crime levels are low.</p>"
                    "<h2 id='laws'>Laws and cultural differences</h2>"
                    "<h3>Public offences</h3>"
                    "<p>Police may give you an on-the-spot fine for littering.</p>"
                    "<h3>Vaporisers, smoking and e-cigarette bans</h3>"
                    "<p>Vapes and e-cigarettes are banned in Singapore.</p>"
                    "<ul><li>fines</li><li>prison</li></ul>"
                ),
            }
        ]
    },
}


def test_split_sections_keeps_heading_path():
    sections = split_sections(SAMPLE["details"]["parts"][0]["body"])

    assert [path for path, _ in sections] == [
        "Crime",
        "Laws and cultural differences > Public offences",
        "Laws and cultural differences > Vaporisers, smoking and e-cigarette bans",
    ]
    assert "fines\nprison" in sections[2][1]


def test_parse_country_metadata():
    documents = parse_country(SAMPLE)
    littering = documents[1]

    assert littering.metadata["country_slug"] == "singapore"
    assert littering.metadata["source"].endswith("/singapore/safety-and-security")
    assert littering.page_content.startswith("Singapore - Safety and security - Laws")
    # 다시 파싱해도 같은 ID → 재적재 시 중복 없음
    assert littering.metadata["chunk_id"] == parse_country(SAMPLE)[1].metadata["chunk_id"]


def test_resolve_country_slugs():
    countries = {"united-arab-emirates": "United Arab Emirates", "usa": "USA"}
    with patch.object(retrieval, "load_countries", return_value=countries):
        assert retrieval.resolve_country_slugs(
            ["United Arab Emirates", "usa", "Atlantis"]
        ) == ["united-arab-emirates", "usa"]


def test_rrf_prefers_documents_found_by_both():
    a, b, c = (
        Document(page_content=x, metadata={"chunk_id": x}) for x in "abc"
    )
    assert [d.page_content for d in retrieval.rrf([[a, b], [b, c]])][0] == "b"


def test_mofa_topics():
    assert generation.mofa_topics("일본에 무비자로 며칠까지 있을 수 있어?") == ["entry_visa"]
    assert generation.mofa_topics("주태국 한국 대사관 전화번호 알려줘", "visa") == ["embassy"]
    assert generation.mofa_topics("이스라엘 여행경보 몇 단계야?") == ["travel_alarm"]
    # 단어가 없어도 LLM이 비자·입국 질문으로 판정하면 입국 요건으로 봅니다.
    assert generation.mofa_topics("거기는 며칠 있을 수 있어?", "visa") == ["entry_visa"]
    # 국적과 무관한 질문은 FCDO 검색으로 갑니다.
    assert generation.mofa_topics("태국 여행 유의할 점 알려줘") == []
    assert generation.mofa_topics("일본에서 비자카드 쓸 수 있어?") == []
    # 여권 분실은 "대사관"이라는 말이 없어도 한국 공관 연락처로 답합니다.
    assert generation.mofa_topics("호치민에서 여권 잃어버리면 어디로 연락해야 하나요", "passport_lost") == ["embassy"]
    # 도난·체포·사고는 FCDO 문서와 함께 답하므로 외교부 데이터만으로 답하지 않습니다.
    assert generation.mofa_topics("태국에서 체포되면 대사관에 연락해야 해?", "incident") == []
    assert generation.mofa_topics("방콕에서 지갑 도난당하면 어떻게 해?", "incident") == []


def test_incident_context_points_to_korean_embassy():
    from langchain_core.documents import Document
    from services.travel import mofa

    embassies = mofa.embassy_documents(["vietnam"])
    if not embassies:
        pytest.skip("외교부 데이터(data/mofa)가 없으면 건너뜁니다.")
    fcdo = Document(page_content="Report the loss to the British Embassy.", metadata={
        "country": "Vietnam travel advice", "country_slug": "vietnam", "section": "Crime",
        "source": "https://www.gov.uk/foreign-travel-advice/vietnam/safety-and-security",
    })
    context = generation.format_context(embassies + [fcdo], {})
    assert "[문서 1]은 그 나라에 있는 대한민국 공관 연락처입니다" in context
    assert "영국 대사관·영사관·FCDO 연락처는 옮기지 마세요" in context
    # LLM이 공관 안내를 빠뜨려도 고정 안내가 함께 나갑니다.
    notice = generation.embassy_notices("incident", ["vietnam"])
    assert len(notice) == 1 and "+82-2-3210-0404" in notice[0]
    assert generation.embassy_notices("other", ["vietnam"]) == []
    # 공관 문서가 없으면 지시문도 붙지 않습니다.
    assert "대한민국 공관 연락처입니다" not in generation.format_context([fcdo], {})


def test_mofa_entry_visa_text():
    row = {
        "country_nm": "캐나다",
        "gnrl_pspt_visa_cn": "복수여권:O (6개월) 단수여권:인정",
        "nvisa_entry_evdc_cn": "",
        "remark": "외교관여권 소지자 : * eTA 사전 등록 필요 \\n 일반여권 소지자 : * eTA 사전 등록 필요",
    }
    text = mofa.describe_entry_visa([row], "캐나다 갈 때 eTA 받아야 해?")
    assert "사증(비자) 없이 입국" in text
    assert "비고: * eTA 사전 등록 필요" in text
    assert "이 데이터에 없습니다" not in text

    # X는 무비자 불가, "-"와 빈칸은 정보 없음입니다. gnrl_pspt_visa_yn 은 보지 않습니다.
    assert "사증(비자)이 필요합니다" in mofa.describe_entry_visa(
        [{"country_nm": "가나", "gnrl_pspt_visa_cn": "X", "gnrl_pspt_visa_yn": "Y"}]
    )
    assert mofa.describe_entry_visa([{"country_nm": "싱가포르", "gnrl_pspt_visa_cn": "-"}]) is None

    # 데이터에 없는 ESTA를 물으면 없다고 밝힙니다.
    usa = {"country_nm": "미합중국", "gnrl_pspt_visa_cn": "90일", "nvisa_entry_evdc_cn": "일반여권 소지자 : 상호주의"}
    assert "이 데이터에 없습니다" in mofa.describe_entry_visa([usa], "ESTA 신청해야 해?")


def test_mofa_answer_abstains_without_data():
    with patch.object(mofa, "load", return_value=("2026-12-12", {})):
        result = mofa.answer(["embassy"], ["thailand"])

    assert result["answerable"] is False
    assert result["sources"] == []


def test_mofa_answer_cites_each_country():
    rows = {
        "TH": [{"country_nm": "태국", "alarm_lvl": "2", "remark": "딱 주"},
               {"country_nm": "태국", "alarm_lvl": "3", "remark": "파타니 주"}],
    }
    with patch.object(mofa, "load", return_value=("2026-12-12", rows)):
        result = mofa.answer(["travel_alarm"], ["thailand", "japan"])

    assert result["answerable"] is True
    assert result["citations"] == [1]
    # 높은 단계가 먼저 나옵니다.
    assert result["answer"].index("3단계 출국권고") < result["answer"].index("2단계 여행자제")
    assert "Japan" in result["answer"]


def test_slug_to_iso2_covers_countries():
    assert mofa.SLUG_TO_ISO2["usa"] == "US"
    assert mofa.SLUG_TO_ISO2["turkey"] == "TR"
    assert len(set(mofa.SLUG_TO_ISO2.values())) == len(mofa.SLUG_TO_ISO2)


app = FastAPI()
app.include_router(travel.router)
client = TestClient(app)


def test_travel_chat():
    expected = {"answer": "벌금이 있습니다.", "answerable": True, "citations": [1]}

    with patch("routers.travel.generation.ask", new_callable=AsyncMock) as mock_ask:
        mock_ask.return_value = expected
        response = client.post(
            "/travel/chat", json={"question": "싱가포르에서 쓰레기 버리면 벌금?"}
        )

    assert response.status_code == 200
    assert response.json() == expected


def test_named_in_checks_question_text():
    from services.travel.country_names import korean_names_ready, named_in

    if not korean_names_ready():
        pytest.skip("외교부 데이터(data/mofa)가 없으면 한국어 이름 확인을 건너뜁니다.")

    assert named_in("일본에서 운전하려면 뭐가 필요해?", "japan")
    assert named_in("두바이에서 술 마셔도 돼?", "united-arab-emirates")
    assert named_in("인도네시아 수돗물 마셔도 돼?", "indonesia")
    # LLM이 가상 국가를 실제 나라로 바꿔도 질문에 그 이름이 없으면 통과하지 못합니다.
    assert not named_in("엘도라도 왕국 입국할 때 비자 필요해?", "el-salvador")
    assert not named_in("제노비아 공국에 술 가져가도 돼?", "libya")
    assert not named_in("그럼 전자담배는?", "japan")


def test_mentioned_accepts_other_spellings_but_not_fake_countries():
    from services.travel.country_names import korean_names_ready, mentioned

    if not korean_names_ready():
        pytest.skip("외교부 데이터(data/mofa)가 없으면 한국어 이름 확인을 건너뜁니다.")

    # LLM이 짚은 단어가 질문에 있고 나라 이름과 발음이 비슷하면 통과합니다.
    assert mentioned("싱가폴 전담 들고가면 진짜 벌금임?", "singapore", ["싱가폴"])
    assert mentioned("말레이지아가는데술가져가도되나요", "malaysia", ["말레이지아"])
    assert mentioned("일본에서 운전하려면 뭐가 필요해?", "japan", [])
    # 가상 국가는 LLM이 실제 나라와 짝지어도 이름이 비슷하지 않아 통과하지 못합니다.
    assert not mentioned("엘도라도 왕국 입국할 때 비자 필요해?", "el-salvador", ["엘도라도 왕국"])
    assert not mentioned("제노비아 공국에 술 가져가도 돼?", "libya", ["제노비아 공국"])
    assert not mentioned("나니아 왕국은 치안이 어때?", "tanzania", ["나니아"])
    # 질문에 없는 단어는 LLM이 적어도 쓰지 않습니다.
    assert not mentioned("그럼 전자담배는?", "singapore", ["싱가폴"])


def test_question_type_decides_the_search_query():
    from services.travel.retrieval import HEALTH_DISASTER_QUERY, SAFETY_QUERY, SearchPlan

    def plan(query, kind):
        return SearchPlan(
            countries=["Philippines"], country_mentions=[], specific_topic="", culture_overview=False,
            question_type=kind, english_query=query,
        )

    # 치안: 범죄 소제목으로만 찾습니다.
    crime = plan("Philippines safety security", "crime")
    assert (crime.query, crime.extra_query) == (SAFETY_QUERY, None)
    # 넓은 안전: 범죄 소제목을 먼저 찾고 건강·자연재해 문단을 덧붙입니다.
    general = plan("Is Mexico safe", "general_safety")
    assert (general.query, general.extra_query) == (SAFETY_QUERY, HEALTH_DISASTER_QUERY)
    # 대상이 있는 안전(수돗물, 지진)을 포함해 그 밖의 유형은 원래 검색어 그대로입니다.
    for kind in ("specific_risk", "other", "visa", "incident"):
        water = plan("drinking tap water Indonesia safety", kind)
        assert (water.query, water.extra_query) == ("drinking tap water Indonesia safety", None)


def test_general_safety_keeps_query_when_topic_is_an_activity():
    from services.travel.retrieval import HEALTH_DISASTER_QUERY, SAFETY_QUERY, SearchPlan

    def plan(topic, question_type="general_safety"):
        return SearchPlan(
            countries=["Nepal"], country_mentions=[], specific_topic=topic, culture_overview=False,
            question_type=question_type, english_query="safety trekking in Nepal",
        )

    # 활동을 짚은 안전 질문은 LLM 검색어를 그대로 쓰고, 건강·자연재해 문단은 그대로 덧붙입니다.
    assert plan("trekking").query == "safety trekking in Nepal"
    assert plan("trekking").extra_query == HEALTH_DISASTER_QUERY
    # 주제가 없거나 '안전', '치안'을 뜻하는 말뿐이면 범죄 소제목 검색어입니다.
    for topic in ("", "safety", "general safety", "crime", "travel safety"):
        assert plan(topic).query == SAFETY_QUERY
    # 치안 질문은 주제가 적혀 있어도 범죄 소제목 검색어입니다.
    assert plan("pickpocketing", "crime").query == SAFETY_QUERY


def test_general_safety_puts_crime_first_then_health_and_disasters():
    from langchain_core.documents import Document
    from services.travel.retrieval import HEALTH_DISASTER_QUERY, SAFETY_QUERY, SearchPlan

    def docs(*names):
        return [Document(page_content=name, metadata={"chunk_id": name}) for name in names]

    found = {
        SAFETY_QUERY: docs("crime1", "crime2", "crime3", "crime4", "crime5"),
        HEALTH_DISASTER_QUERY: docs("crime1", "health", "weather", "flood"),
    }
    plan = SearchPlan(
        countries=["Mexico"], country_mentions=[], specific_topic="", culture_overview=False,
        question_type="general_safety", english_query="Is Mexico safe",
    )
    with patch.object(generation, "retrieve", side_effect=lambda query, slugs, mode, k: found[query][:k]):
        result = generation.retrieve_for(plan, ["mexico"], "hybrid", 5)
    assert [doc.page_content for doc in result] == ["crime1", "crime2", "crime3", "health", "weather"]


def test_visa_button_is_answered_from_mofa_data():
    from services.travel.guide import question_for

    question = question_for("visa", "대만")
    assert generation.mofa_topics(question) == ["entry_visa"]
    # LLM이 "여권만 있으면 됨?"을 입국 허가 질문으로 보면 "비자"라는 말이 없어도 외교부로 갑니다.
    assert generation.mofa_topics("대만 갈건데 걍 여권만 있으면 됨?", "visa") == ["entry_visa"]
    assert generation.mofa_topics("호텔에 여권 맡겨도 돼?") == []


def test_territories_use_the_country_document():
    from services.travel.country_names import territory_notices
    from services.travel.retrieval import resolve_country_slugs

    assert resolve_country_slugs(["Guam"]) == ["usa"]
    assert resolve_country_slugs(["Northern Mariana Islands", "USA"]) == ["usa"]
    assert len(territory_notices("괌에서 조심해야할거?", ["usa"])) == 1
    assert territory_notices("미국에서 조심해야할거?", ["usa"]) == []


# --- /travel/chat/stream: 이벤트 종류 ---

def stream_events(prepared, chunks=()):
    """prepare 결과와 LLM 조각을 가짜로 넣고 SSE 응답을 (이벤트, 데이터) 목록으로 읽습니다."""
    import json

    class FakeChain:
        async def astream(self, _):
            for chunk in chunks:
                yield chunk

    with patch.object(generation, "prepare", new=AsyncMock(return_value=prepared)), \
            patch.object(generation, "text_chain", FakeChain()):
        response = client.post("/travel/chat/stream", json={"question": "질문"})

    assert response.status_code == 200
    events = []
    for block in response.text.strip().split("\n\n"):
        event, data = block.split("\n", 1)
        events.append((event.removeprefix("event: "), json.loads(data.removeprefix("data: "))))
    return events


def search_info(outcome="answer", source="fcdo"):
    return {"source": source, "outcome": outcome}


def ask_with(prepared, chunks=()):
    """prepare 결과와 LLM 조각을 가짜로 넣고 /travel/chat 이 쓰는 ask 를 부릅니다."""
    import asyncio

    class FakeChain:
        async def astream(self, _):
            for chunk in chunks:
                yield chunk

    with patch.object(generation, "prepare", new=AsyncMock(return_value=prepared)), \
            patch.object(generation, "text_chain", FakeChain()):
        return asyncio.run(generation.ask("질문", []))


def test_chat_uses_the_same_rules_as_stream():
    from langchain_core.documents import Document

    document = Document(page_content="내용", metadata={
        "country": "Japan travel advice", "country_slug": "japan", "section": "Road travel",
        "source": "https://www.gov.uk/foreign-travel-advice/japan/safety-and-security",
    })
    prepared = ([document], "없음", search_info(), "근거 없음", None)

    # 근거가 없다는 표시가 나오면 화면처럼 보류로 바꿉니다.
    result = ask_with(prepared, ["NO_", "ANSWER"])
    assert (result["answerable"], result["citations"]) == (False, [])
    assert "NO_ANSWER" not in result["answer"]

    # 답했으면 글 안의 [1] 표시가 인용 번호가 됩니다.
    result = ask_with(prepared, ["헬멧을 써야 합니다", "[1]."])
    assert (result["answerable"], result["citations"]) == (True, [1])
    assert result["answer"] == "헬멧을 써야 합니다[1]."
    assert result["sources"][0]["number"] == 1


DOCUMENT = Document(
    page_content="Chewing gum is banned.",
    metadata={"country": "Singapore", "section": "Laws", "source": "https://www.gov.uk/x"},
)


def test_stream_answer_sends_deltas_and_cited_numbers():
    events = stream_events(
        ([DOCUMENT], "없음", search_info(), generation.NO_ANSWER, None),
        ["껌은 ", "금지입니다 [1]", " [7]"],
    )

    assert [name for name, _ in events] == ["search", "sources", "delta", "delta", "delta", "done"]
    assert "".join(data["content"] for name, data in events if name == "delta") == "껌은 금지입니다 [1] [7]"
    # 없는 문서 번호([7])는 인용으로 치지 않습니다.
    assert events[-1][1] == {
        "outcome": "answer", "source": "fcdo", "citations": [1], "license": generation.LICENSE_NOTICE,
    }


def test_stream_abstains_when_model_marks_no_answer():
    events = stream_events(
        ([DOCUMENT], "없음", search_info(), generation.NO_ANSWER, None),
        ["NO_", "ANSWER"],
    )

    # 표시 단어는 화면으로 나가지 않고 보류 안내로 바뀝니다.
    assert [name for name, _ in events] == ["search", "sources", "abstain", "done"]
    assert events[2][1]["message"] == generation.not_found_message([])


def test_stream_clarify_when_country_missing():
    events = stream_events(
        ([], "없음", search_info("clarify"), generation.COUNTRY_ASK, None)
    )

    assert [name for name, _ in events] == ["search", "sources", "clarify", "done"]
    assert events[2][1]["message"] == generation.COUNTRY_ASK
    assert events[-1][1]["outcome"] == "clarify"


def test_stream_mofa_answer_in_one_delta():
    direct = {
        "answer": "일본: 무비자 90일", "answerable": True, "citations": [1],
        "sources": [{"number": 1, "country": "일본", "section": "입국허가요건", "url": "u"}],
    }
    events = stream_events(([], "없음", search_info(source="mofa"), generation.NO_ANSWER, direct))

    assert [name for name, _ in events] == ["search", "sources", "delta", "done"]
    assert events[-1][1]["source"] == "mofa"
    assert events[-1][1]["license"] == mofa.LICENSE_NOTICE


def test_stream_error_event_hides_details():
    with patch.object(generation, "prepare", new=AsyncMock(side_effect=RuntimeError("secret-key"))):
        response = client.post("/travel/chat/stream", json={"question": "질문"})

    assert "event: error" in response.text
    assert "secret-key" not in response.text


def test_stream_abstains_when_mark_comes_after_text():
    events = stream_events(
        ([DOCUMENT], "없음", search_info(), generation.NO_ANSWER, None),
        ["문서에 없습니다. ", "[NO_", "ANSWER]"],
    )

    names = [name for name, _ in events]
    assert names[-2:] == ["abstain", "done"]
    # 표시 단어는 한 글자도 화면으로 나가지 않습니다.
    sent = "".join(data["content"] for name, data in events if name == "delta")
    assert "NO_" not in sent and "[" not in sent


def test_stream_abstains_on_uncited_refusal_sentence():
    events = stream_events(
        ([DOCUMENT], "없음", search_info(), generation.NO_ANSWER, None),
        ["제공된 문서에서 미국에서 조심해야 할 ", "사항을 확인할 수 없습니다."],
    )
    assert [name for name, _ in events][-2:] == ["abstain", "done"]

    # 인용이 붙은 답 안의 "확인할 수 없습니다"는 답의 일부이므로 그대로 둡니다.
    events = stream_events(
        ([DOCUMENT], "없음", search_info(), generation.NO_ANSWER, None),
        ["껌은 금지입니다 [1]. 벌금 액수는 확인할 수 없습니다."],
    )
    assert events[-1][1]["outcome"] == "answer"


# --- 추천 질문 가이드 ---

def test_guide_lists_topics_with_country_slot():
    response = client.get("/travel/guide")

    assert response.status_code == 200
    topics = response.json()["topics"]
    assert [topic["title"] for topic in topics] == [
        "비자·입국", "전자담배·담배", "상비약 반입", "술", "마약·대마", "운전", "사진·드론", "복장·종교·공공 예절", "치안·사기",
    ]
    assert all("{country}" in topic["question"] for topic in topics)


def test_frontend_default_guide_matches_server():
    # 화면은 서버가 깨어나기 전에 frontend/src/guideDefaults.json 으로 버튼을 먼저 그립니다.
    # services/travel/guide.py 의 TOPICS 나 COUNTRIES 를 바꾸면 이 파일도 같이 바꿔야 합니다.
    import json
    from pathlib import Path

    path = Path(__file__).parent.parent / "frontend" / "src" / "guideDefaults.json"
    defaults = json.loads(path.read_text(encoding="utf-8"))

    assert defaults == client.get("/travel/guide").json(), "guideDefaults.json 이 서버의 가이드와 다릅니다"


def test_notices_cover_korean_law_only():
    from services.travel.guide import notices_for, question_for

    assert "한국 법" in notices_for(question_for("drugs", "태국"))[0]
    # 상비약은 답변 위의 성분 안내(ingredients.py)로만 알립니다. 아래 카드가 그 안내와 어긋난 적이 있습니다.
    assert notices_for(question_for("medicine", "태국")) == []
    assert notices_for(question_for("manners", "일본")) == []
    # 한국 면허 표에 없는 나라의 운전 질문에는 안내를 붙이고, 표로 답한 나라에는 붙이지 않습니다.
    assert "면허를 발급한 나라" in notices_for(question_for("driving", "인도네시아"))[0]
    assert notices_for(question_for("driving", "일본"), unlisted=[]) == []
    assert notices_for("브라질에서 음주운전하면 처벌이 어떻게 돼?") == []


def test_uk_only_licence_sentences_do_not_reach_llm():
    text = (
        "You cannot buy an\nIDP\noutside the UK, so get one before you travel. You can use an IDP for one year.\n"
        "If you still have a paper driving licence, you may need to update it to a\nphotocard licence\n. "
        "Check if you need a\nUK sticker to drive your car outside the UK\n. You must wear a seatbelt."
    )
    cleaned = generation.drop_uk_only(text)

    assert "outside the UK" not in cleaned and "paper" not in cleaned and "sticker" not in cleaned
    assert "Get an IDP before you travel." in cleaned
    assert "You can use an IDP for one year." in cleaned and "You must wear a seatbelt." in cleaned


def test_korean_license_table_values():
    from services.travel import driving_license as table
    from services.travel.parse import load_countries

    assert "국제운전면허증이 필요합니다" in table.describe("france")
    assert "국제운전면허증이 필요합니다" in table.describe("germany")
    assert "둘 중 하나만" in table.describe("turkey")
    assert "현지 면허가 필요합니다" in table.describe("china")
    assert "일부 주에서만" in table.describe("mexico")
    # 목록에 없는 나라는 "안 된다"고 단정하지 않고 값을 비워 둡니다.
    assert table.describe("indonesia") is None

    listed = table.ENGLISH_OK | table.IDP_OK | set(table.ENGLISH_REGIONS)
    assert not listed & set(table.LOCAL_ONLY)
    assert set(table.EXTRA) <= listed
    countries = load_countries()
    if countries:
        assert listed | set(table.LOCAL_ONLY) <= set(countries)


def test_korean_license_goes_first_in_context():
    from services.travel.driving_license import license_documents

    licenses = license_documents("프랑스에서 운전하려면 뭐가 필요해?", ["france"])
    context = generation.format_context(licenses + [DOCUMENT], {})

    assert context.startswith("[문서 1] 프랑스 / 한국 운전면허 인정 여부")
    assert "[문서 2] Singapore" in context
    assert "[확인] [문서 1]은 한국에서 받은 면허에 대한 확정 정보" in context
    assert "한국도로교통공단" in generation.license_text_for(licenses + [DOCUMENT])

    # 운전 질문이 아니거나 음주운전 처벌만 물으면 넣지 않고, 다른 질문의 글은 그대로입니다.
    assert license_documents("프랑스 치안 어때?", ["france"]) == []
    assert license_documents("브라질에서 음주운전하면 처벌이 어떻게 돼?", ["brazil"]) == []
    assert generation.format_context([DOCUMENT], {}) == generation.format_documents([DOCUMENT])
    # 오토바이를 물으면 보통면허로는 안 된다는 점을 함께 넣습니다.
    assert "2종 소형" in license_documents("태국에서 오토바이 타도 돼?", ["thailand"])[0].page_content


def test_uk_licence_sentences_dropped_only_with_korean_table():
    from services.travel.driving_license import license_documents

    australia = Document(
        page_content=(
            "Australia - Road travel\nYou can use a UK photocard driving licence to drive in Australia. "
            "If you have a permanent visa, you can drive using your UK licence for up to 3 months. "
            "To continue driving, you must get an Australian licence within this 3-month period. "
            "You must always wear a seat belt. "
            "Hire car companies often have stricter requirements, such as holding an IDP."
        ),
        metadata={**DOCUMENT.metadata, "country": "Australia", "country_slug": "australia"},
    )
    licenses = license_documents("호주의 운전 규정", ["australia"])
    with_table = generation.format_documents(licenses + [australia])

    assert "UK" not in with_table and "3-month" not in with_table
    assert "Australia - Road travel" in with_table
    assert "seat belt" in with_table and "Hire car companies" in with_table
    # 표가 없으면(운전 질문이 아니거나 목록에 없는 나라) 문서를 그대로 둡니다.
    assert "UK photocard driving licence" in generation.format_documents([australia])


def test_display_name_can_be_asked_again():
    from services.travel.country_names import display_name, korean_names_ready, named_in

    if not korean_names_ready():
        pytest.skip("외교부 데이터(data/mofa)가 없으면 한국어 이름 확인을 건너뜁니다.")

    assert display_name("usa") == "미국"
    assert display_name("thailand") == "태국"
    # 화면이 이 이름으로 추천 질문을 만들어 보내므로 나라 확인을 통과해야 합니다.
    for slug in ("usa", "turkey", "nepal", "japan", "monaco", "united-arab-emirates"):
        assert named_in(f"{display_name(slug)}의 운전 규정", slug)


def test_missing_topics_flags_what_documents_do_not_cover():
    from services.travel.guide import VAPE, missing_topics, notices_for, question_for
    from services.travel.generation import LIKELY_FINE, not_found_message

    tobacco_only = [Document(page_content="You can bring 200 cigarettes.", metadata={})]
    vape_document = [Document(page_content="Vapes and e-cigarettes are banned.", metadata={})]
    question = question_for("vape", "대만")

    assert missing_topics(question, tobacco_only) == [VAPE]
    assert missing_topics(question, vape_document) == []
    # '기술', '예술'의 술은 술 질문이 아닙니다.
    assert missing_topics("일본 예술 공연 볼 때 주의할 점은?", tobacco_only) == []
    # 전자담배가 문서에 없을 때 따로 띄우던 상자는 없앴고, 보류 안내도 "문제없을 가능성"을 말하지 않습니다.
    assert notices_for(question) == []
    assert LIKELY_FINE not in not_found_message([VAPE])


def test_staged_topic_only_for_tobacco_and_alcohol_buttons(monkeypatch):
    from services.travel.guide import ALCOHOL_WORDS, STAGED, TOBACCO_WORDS, question_for, staged_topic

    assert staged_topic(question_for("vape", "일본")) is STAGED["vape"]
    assert staged_topic(question_for("alcohol", "태국")) is STAGED["alcohol"]
    # 다른 버튼과 직접 쓴 질문은 기존 검색 그대로
    assert staged_topic(question_for("drugs", "태국")) is None
    assert staged_topic("일본에서 담배 피면 벌금 있어?") is None
    monkeypatch.setenv("TRAVEL_STAGED_SEARCH", "off")
    assert staged_topic(question_for("vape", "일본")) is None

    assert TOBACCO_WORDS.search("Smoking is illegal on the streets of Tokyo.")
    assert not TOBACCO_WORDS.search("Smoke can accumulate in valleys during bushfires.")
    assert TOBACCO_WORDS.search("You cannot buy vapes in Vietnam.")
    assert not TOBACCO_WORDS.search("seasonal regional smoke haze")
    assert not TOBACCO_WORDS.search("Water can evaporate quickly.")
    assert ALCOHOL_WORDS.search("Drink spiking happens in bars.")
    assert not ALCOHOL_WORDS.search("Drinking water is safe.")


def test_translation_checks_and_lookup(monkeypatch):
    from services.travel import translation

    english = "It is illegal to drink in public between 10:30pm and 7am. You can get a fine of 5,000 baht."
    good = "밤 10시 30분부터 아침 7시 사이에 공공장소에서 술을 마시는 것은 불법입니다.\n5000바트의 벌금을 받을 수 있습니다."
    assert translation.problems(english, good) == []
    assert "english" in translation.problems(english, english)
    assert translation.problems(english, "공공장소에서 술을 마시는 것은 불법입니다. 벌금을 받을 수 있습니다.")[0].startswith("numbers:")
    assert "term" in translation.problems("Vapes are banned.", "Vapes 는 금지입니다. 이 물건은 반입할 수 없습니다.")
    assert translation.AMBIGUOUS_NOT_OR.search("not leaving drinks unattended or asking a trusted friend")
    assert not translation.AMBIGUOUS_NOT_OR.search("Do not drink or smoke in public.")

    doc = Document(page_content="Singapore - Laws - Alcohol\n" + english, metadata={"chunk_id": "a"})
    saved = {"a": {"ko": good, "source_hash": translation.source_hash(doc.page_content)}}
    monkeypatch.setattr(translation, "load", lambda: saved)
    assert translation.korean_for(doc) == good
    # 검사에 걸려 번역을 저장하지 않은 문단은 영어 원문을 씁니다.
    saved["b"] = {"source_hash": translation.source_hash(doc.page_content), "problems": ["numbers:2"]}
    rejected = Document(page_content=doc.page_content, metadata={"chunk_id": "b"})
    assert translation.korean_for(rejected) is None
    assert generation.text_for_llm(rejected, set()) == doc.page_content
    # LLM에는 머리글 + 한국어 번역이 넘어갑니다.
    assert generation.text_for_llm(doc, set()) == "Singapore - Laws - Alcohol\n" + good
    # 원문이 바뀌었거나 꺼 두면 영어 원문을 씁니다.
    changed = Document(page_content="Singapore - Laws - Alcohol\nNew text.", metadata={"chunk_id": "a"})
    assert translation.korean_for(changed) is None
    monkeypatch.setenv("TRAVEL_USE_TRANSLATION", "off")
    assert translation.korean_for(doc) is None


def test_staged_retrieve_keeps_only_topic_paragraphs(monkeypatch):
    from services.travel.guide import STAGED

    def doc(chunk_id, text, slug="japan"):
        return Document(page_content=text, metadata={"chunk_id": chunk_id, "section": chunk_id, "country_slug": slug})

    smoking = doc("smoking", "Smoking is illegal on the streets of Tokyo.")
    medication = doc("medication", "It is illegal to carry some medicines.")
    results = {1: [medication], 2: [medication, smoking], 3: [smoking, medication]}
    queries = STAGED["vape"]["queries"]
    monkeypatch.setattr(
        retrieval, "retrieve", lambda query, slugs, mode, top_k: results[queries.index(query) + 1]
    )

    documents, stages = retrieval.staged_retrieve(STAGED["vape"], ["japan"])
    # 주제 단어가 없는 약 문단은 버리고, 같은 문단은 한 번만 받습니다.
    assert documents == [smoking]
    assert [stage["sections"] for stage in stages] == [[], ["smoking"], []]

    # 세 검색에서 하나도 못 받으면 그 나라 문서 전체에서 단어로 찾습니다.
    monkeypatch.setattr(retrieval, "retrieve", lambda query, slugs, mode, top_k: [medication])
    monkeypatch.setattr(retrieval, "load_all_documents", lambda: (medication, smoking, doc("other", "Smoking ban.", "laos")))
    documents, stages = retrieval.staged_retrieve(STAGED["vape"], ["japan"])
    assert documents == [smoking] and stages[-1]["stage"] == "scan"

    # 문서 전체에도 없으면 빈 목록 (generation.prepare 가 LLM 없이 "문서에 없음"으로 답합니다).
    monkeypatch.setattr(retrieval, "load_all_documents", lambda: (medication,))
    assert retrieval.staged_retrieve(STAGED["vape"], ["japan"])[0] == []


def test_on_topic_drops_paragraphs_that_only_mention_the_topic():
    from services.travel.guide import ALCOHOL_WORDS

    def doc(section, body):
        return Document(page_content=f"Japan travel advice - {section}\n{body}", metadata={"section": section})

    # 운전 문단에 음주운전이 한 번 나오는 정도로는 술 문단으로 보지 않습니다.
    driving = "You need an international driving permit to drive here. " * 13 + "Do not drive after drinking alcohol."
    assert len(driving.split()) > 100
    assert not retrieval.on_topic(ALCOHOL_WORDS, doc("Road travel", driving))
    # 소제목이 술이면 본문 길이와 상관없이 받습니다.
    assert retrieval.on_topic(ALCOHOL_WORDS, doc("Alcohol laws and bans", driving))
    # 소제목은 지역 이름이어도 짧은 문단이 술 이야기면 받습니다.
    assert retrieval.on_topic(ALCOHOL_WORDS, doc("Goa", "Drinking alcohol in public places is banned. You can be fined."))
    assert not retrieval.on_topic(ALCOHOL_WORDS, doc("Goa", "Beaches can be crowded."))


def test_ingredient_notes_state_what_was_checked():
    from services.travel.guide import question_for
    from services.travel.ingredients import ingredient_notes

    assert ingredient_notes("일본에 감기약 가져가도 돼?", ["japan"]) == [
        "이 나라 안내에서 확인된 주의 성분: 슈도에페드린(코감기약·종합감기약), 코데인(기침약·진통제)\n"
        "가져가는 약에 이 성분이 있는지 포장의 성분표를 확인해 보세요."
    ]
    assert ingredient_notes("태국에 감기약 가져가도 돼?", ["thailand"]) == [
        "이 나라 안내에는 따로 적힌 주의 성분이 없어요. "
        "더 알아보고 싶다면 외교부 해외안전여행에서 한 번 더 확인할 수 있어요."
    ]
    # 두 나라를 함께 물으면 어느 나라 이야기인지 앞에 붙습니다.
    both = ingredient_notes("일본이랑 태국에 감기약 가져가도 돼?", ["japan", "thailand"])
    assert len(both) == 2 and all(": 이 나라 안내" in note for note in both)

    assert ingredient_notes("일본에 멀미약 챙겨가도 돼?", ["japan"])
    assert ingredient_notes(question_for("driving", "일본"), ["japan"]) == []
    assert ingredient_notes("일본 식당 예약은 어떻게 해?", ["japan"]) == []


def test_ingredient_table_matches_documents():
    from services.travel.ingredients import BY_COUNTRY, scan
    from services.travel.parse import load_all_documents

    documents = load_all_documents()
    if not documents:
        pytest.skip("FCDO 문서(data/travel_advice)가 없으면 건너뜁니다.")
    assert scan(documents) == BY_COUNTRY


def test_stream_abstain_does_not_contradict_ingredient_note():
    info = {**search_info(), "ingredients": ["이 나라 안내에는 따로 적힌 주의 성분이 없어요."]}
    events = stream_events(([DOCUMENT], "없음", info, generation.NO_ANSWER, None), ["NO_ANSWER"])

    assert generation.LIKELY_FINE not in events[2][1]["message"]


def test_driving_notice_points_to_korean_embassy(monkeypatch):
    from services.travel import mofa
    from services.travel.guide import notices_for, question_for

    rows = {"MN": [
        {"embassy_ty_cd_nm": "총영사관", "embassy_kor_nm": "주 다른곳 대한민국 총영사관", "embassy_cd": "mn-x", "tel_no": "2"},
        {"embassy_ty_cd_nm": "대사관", "embassy_kor_nm": "주 몽골 대한민국 대사관", "embassy_cd": "mn", "tel_no": "+976-1"},
    ]}
    monkeypatch.setattr(mofa, "load", lambda topic: ("2026-12-12", rows))
    question = question_for("driving", "몽골")

    notice = notices_for(question, unlisted=["mongolia"])[0]
    assert "국제운전면허증(1949년 협약)으로는 운전할 수 없습니다" in notice
    assert "주 몽골 대한민국 대사관(전화 +976-1, https://overseas.mofa.go.kr/mn-ko/index.do)에서 확인하세요" in notice
    assert "총영사관" not in notice and "해외안전여행" not in notice

    # 공관이 없는 나라는 기존 문구 그대로
    assert notices_for(question, unlisted=["maldives"]) == notices_for(question)
    both = notices_for(question, unlisted=["mongolia", "maldives"])
    assert "주 몽골" in both[0] and "해외안전여행" in both[1]


def test_1949_permit_rejected_only_when_document_says_so():
    from services.travel import driving_license
    from services.travel.guide import notices_for

    def kind(slug):
        found = driving_license.convention_1968(slug)
        return found and found[0]

    assert [kind(slug) for slug in ("mongolia", "nepal", "ukraine")] == ["only"] * 3
    # 1968년 협약이 필요하다고만 적힌 나라는 안 된다고 단정하지 않습니다.
    assert kind("kazakhstan") == "needs"
    assert "인정되지 않을 수 있으니" in notices_for("운전해도 돼?", unlisted=["kazakhstan"])[0]
    assert kind("brazil") is None and kind("indonesia") is None
    # 터키 문서도 1949년 협약을 받지 않는다고 하지만, 한국 면허 표에 값이 있으면 표가 먼저입니다.
    assert kind("turkey") is None

    doc = driving_license.license_documents("몽골에서 운전해도 돼?", ["mongolia"])[0]
    assert "운전할 수 없습니다" in doc.page_content
    assert "gov.uk" in doc.metadata["source"]
    assert driving_license.license_documents("카자흐스탄 운전", ["kazakhstan"]) == []


def test_not_found_message_does_not_contradict_risk_notice():
    assert generation.LIKELY_FINE in generation.not_found_message([])
    # 안심시키는 문장 뒤에는 심각한 사안이면 다시 확인하라는 말이 따라옵니다.
    assert generation.CHECK_IF_SERIOUS in generation.not_found_message([])
    # 전자담배처럼 처벌 위험 안내가 함께 나가면 "문제 없을 가능성이 높다"고 말하지 않습니다.
    assert generation.LIKELY_FINE not in generation.not_found_message(["처벌 안내"])
