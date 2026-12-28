import json

import pytest

from services.travel import parse


COUNTRY = {
    "title": "Japan",
    "base_path": "/foreign-travel-advice/japan",
    "public_updated_at": "2026-12-01",
    "details": {"parts": [{
        "slug": "safety-and-security",
        "title": "Safety and security",
        "body": "<h2>Crime</h2><p>Crime levels are low.</p><h3>Drink spiking</h3><p>Be careful in bars.</p>",
    }]},
}


@pytest.fixture
def travel_data(tmp_path, monkeypatch):
    """나라 문서 하나만 든 임시 폴더. 실제 data/ 는 건드리지 않습니다."""
    data_dir = tmp_path / "travel_advice"
    data_dir.mkdir()
    (data_dir / "japan.json").write_text(json.dumps(COUNTRY), encoding="utf-8")
    monkeypatch.setattr(parse, "DATA_DIR", data_dir)
    monkeypatch.setattr(parse, "CHUNKS_FILE", tmp_path / "travel_chunks.json")
    parse.load_all_documents.cache_clear()
    yield data_dir
    parse.load_all_documents.cache_clear()


def test_saved_chunks_are_the_same_as_parsing(travel_data, monkeypatch):
    parsed = parse.parse_all_documents()
    assert parse.save_chunks() == len(parsed) == 2

    # 저장된 파일이 있으면 HTML을 다시 나누지 않고, 나눈 결과와 똑같은 문단을 돌려줍니다.
    monkeypatch.setattr(parse, "parse_all_documents", lambda: pytest.fail("다시 나누면 안 됩니다"))
    loaded = parse.load_all_documents()

    assert [(doc.page_content, doc.metadata) for doc in loaded] == [(doc.page_content, doc.metadata) for doc in parsed]


def test_parses_when_the_file_is_missing(travel_data):
    assert parse.load_saved_chunks() is None
    assert len(parse.load_all_documents()) == 2


def test_parses_when_a_document_changed_after_saving(travel_data):
    parse.save_chunks()
    changed = json.loads(json.dumps(COUNTRY).replace("Crime levels are low.", "Crime levels are high."))
    (travel_data / "japan.json").write_text(json.dumps(changed), encoding="utf-8")

    # 문서가 바뀌었는데 예전 문단을 쓰면 안 됩니다. 저장된 파일은 버리고 새로 나눕니다.
    assert parse.load_saved_chunks() is None
    assert any("Crime levels are high." in doc.page_content for doc in parse.load_all_documents())


def test_parses_when_the_file_is_broken(travel_data):
    parse.CHUNKS_FILE.write_text("{ 쓰다 만 파일", encoding="utf-8")

    assert parse.load_saved_chunks() is None
    assert len(parse.load_all_documents()) == 2
