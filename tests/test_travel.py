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
    assert generation.mofa_topics("일본에 무비자로 며칠까지 있을 수 있어?", False) == ["entry_visa"]
    assert generation.mofa_topics("주태국 한국 대사관 전화번호 알려줘", True) == ["embassy"]
    assert generation.mofa_topics("이스라엘 여행경보 몇 단계야?", False) == ["travel_alarm"]
    # 단어가 없어도 LLM이 국적 의존으로 판정하면 입국 요건으로 봅니다.
    assert generation.mofa_topics("거기는 며칠 있을 수 있어?", True) == ["entry_visa"]
    # 국적과 무관한 질문은 FCDO 검색으로 갑니다.
    assert generation.mofa_topics("태국 여행 유의할 점 알려줘", False) == []
    assert generation.mofa_topics("일본에서 비자카드 쓸 수 있어?", False) == []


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

def test_guide_lists_eight_topics_with_country_slot():
    response = client.get("/travel/guide")

    assert response.status_code == 200
    topics = response.json()["topics"]
    assert [topic["title"] for topic in topics] == [
        "전자담배·담배", "상비약 반입", "술", "마약·대마", "운전", "사진·드론", "복장·종교·공공 예절", "치안·사기",
    ]
    assert all("{country}" in topic["question"] for topic in topics)


def test_notices_cover_korean_law_only():
    from services.travel.guide import notices_for, question_for

    assert "한국 법" in notices_for(question_for("drugs", "태국"))[0]
    # 상비약은 답변 위의 성분 안내(ingredients.py)로만 알립니다. 아래 카드가 그 안내와 어긋난 적이 있습니다.
    assert notices_for(question_for("medicine", "태국")) == []
    assert notices_for(question_for("manners", "일본")) == []
    # 면허 인정 여부는 발급한 나라에 따라 달라서 운전 질문에도 안내를 붙입니다.
    assert "면허를 발급한 나라" in notices_for(question_for("driving", "일본"))[0]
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

    tobacco_only = [Document(page_content="You can bring 200 cigarettes.", metadata={})]
    vape_document = [Document(page_content="Vapes and e-cigarettes are banned.", metadata={})]
    question = question_for("vape", "대만")

    assert missing_topics(question, tobacco_only) == [VAPE]
    assert missing_topics(question, vape_document) == []
    # '기술', '예술'의 술은 술 질문이 아닙니다.
    assert missing_topics("일본 예술 공연 볼 때 주의할 점은?", tobacco_only) == []
    assert "전자담배" in notices_for(question, [VAPE])[-1]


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


def test_not_found_message_does_not_contradict_risk_notice():
    assert generation.LIKELY_FINE in generation.not_found_message([])
    # 전자담배처럼 처벌 위험 안내가 함께 나가면 "문제 없을 가능성이 높다"고 말하지 않습니다.
    assert generation.LIKELY_FINE not in generation.not_found_message(["처벌 안내"])
