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
