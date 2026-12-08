from unittest.mock import AsyncMock, patch

from fastapi import FastAPI
from fastapi.testclient import TestClient
from langchain_core.documents import Document

from routers import travel
from services.travel import retrieval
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
