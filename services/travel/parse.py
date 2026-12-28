"""저장된 Content API JSON을 소제목(h2/h3) 단위 Document로 변환합니다.

여행 권고 문서는 "Laws and cultural differences > Smoking and e-cigarette bans"처럼
소제목 하나가 하나의 주제라서, 글자 수로 자르기보다 소제목 단위로 자르는 편이
검색 결과와 인용이 훨씬 깔끔합니다. 너무 긴 소제목만 한 번 더 나눕니다.
"""
import hashlib
import json
import logging
import re
from functools import lru_cache
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

from bs4 import BeautifulSoup
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from services.travel.fetch import DATA_DIR
from services.travel.once import once


logger = logging.getLogger(__name__)

SITE = "https://www.gov.uk"
# 문단을 미리 나눠 저장해 두는 파일. 배포 빌드 때 build_chunks.py 가 만듭니다 (git 에는 올리지 않습니다).
CHUNKS_FILE = DATA_DIR.parent / "travel_chunks.json"
MARKER = "@@HEADING@@"

long_section_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1200,
    chunk_overlap=100,
)


def split_sections(body_html: str) -> list[tuple[str, str]]:
    """본문 HTML을 (소제목 경로, 본문 텍스트) 목록으로 나눕니다."""
    soup = BeautifulSoup(body_html, "html.parser")

    for heading in soup.find_all(["h2", "h3"]):
        title = heading.get_text(" ", strip=True)
        heading.replace_with(f"\n{MARKER}{heading.name}|{title}\n")

    text = soup.get_text("\n")

    sections = []
    h2 = h3 = ""
    lines: list[str] = []

    def flush():
        content = "\n".join(lines).strip()
        if content:
            path = " > ".join(part for part in (h2, h3) if part)
            sections.append((path, content))

    for raw_line in text.splitlines():
        line = re.sub(r"\s+", " ", raw_line).strip()

        if line.startswith(MARKER):
            flush()
            lines = []
            level, title = line[len(MARKER):].split("|", 1)
            if level == "h2":
                h2, h3 = title, ""
            else:
                h3 = title
        elif line:
            lines.append(line)

    flush()
    return sections


def parse_country(data: dict) -> list[Document]:
    country = data["title"]
    slug = data["base_path"].rsplit("/", 1)[-1]
    updated_at = data.get("public_updated_at", "")

    documents = []

    for part in data["details"].get("parts", []):
        url = f"{SITE}{data['base_path']}/{part['slug']}"

        for section, content in split_sections(part.get("body", "")):
            header = f"{country} - {part['title']} - {section or part['title']}"
            pieces = (
                long_section_splitter.split_text(content)
                if len(content) > 1500
                else [content]
            )

            for i, piece in enumerate(pieces):
                documents.append(
                    Document(
                        # 제목 경로를 본문 앞에 붙이면 "Japan 운전" 같은 질문이
                        # 키워드·벡터 검색 모두에서 잘 걸립니다.
                        page_content=f"{header}\n{piece}",
                        metadata={
                            "chunk_id": str(uuid5(NAMESPACE_URL, f"{url}#{section}#{i}")),
                            "country": country,
                            "country_slug": slug,
                            "part": part["slug"],
                            "part_title": part["title"],
                            "section": section,
                            "source": url,
                            "updated_at": updated_at,
                        },
                    )
                )

    return documents


def load_country_files(only: list[str] | None = None) -> list[Path]:
    paths = sorted(DATA_DIR.glob("*.json"))
    return [
        path for path in paths
        if not path.name.startswith("_")
        and (not only or path.stem in only)
    ]


def parse_all_documents() -> list[Document]:
    """나라별 JSON의 HTML을 모두 문단으로 나눕니다. 느린 서버에서는 오래 걸립니다."""
    documents = []
    for path in load_country_files():
        data = json.loads(path.read_text(encoding="utf-8"))
        documents.extend(parse_country(data))
    return documents


def source_fingerprint() -> str:
    """나라별 JSON과 이 파일(나누는 방법)의 내용으로 만든 지문. 하나라도 바뀌면 값이 달라집니다."""
    digest = hashlib.sha256(Path(__file__).read_bytes())
    for path in load_country_files():
        digest.update(path.name.encode("utf-8"))
        digest.update(path.read_bytes())
    return digest.hexdigest()


def save_chunks() -> int:
    """문단을 나눠 CHUNKS_FILE 에 저장하고 문단 수를 돌려줍니다 (build_chunks.py 가 부릅니다)."""
    documents = parse_all_documents()
    payload = {
        "fingerprint": source_fingerprint(),
        "chunks": [{"page_content": doc.page_content, "metadata": doc.metadata} for doc in documents],
    }
    CHUNKS_FILE.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return len(documents)


def load_saved_chunks() -> list[Document] | None:
    """저장해 둔 문단을 읽습니다. 파일이 없거나, 깨졌거나, 만든 뒤에 JSON이나 나누는 방법이 바뀌었으면 None."""
    if not CHUNKS_FILE.exists():
        return None
    try:
        payload = json.loads(CHUNKS_FILE.read_text(encoding="utf-8"))
        if payload["fingerprint"] != source_fingerprint():
            logger.warning("travel chunks file is stale: %s", CHUNKS_FILE)
            return None
        return [Document(page_content=chunk["page_content"], metadata=chunk["metadata"]) for chunk in payload["chunks"]]
    except Exception:
        logger.exception("travel chunks file is unreadable: %s", CHUNKS_FILE)
        return None


# 서버 시작 때의 준비(warmup.py)와 첫 질문이 겹쳐도 한 번만 읽습니다.
@once
def load_all_documents() -> tuple[Document, ...]:
    """모든 문단. 미리 나눠 둔 파일이 있으면 그것을 읽고, 없거나 오래됐으면 여기서 직접 나눕니다."""
    documents = load_saved_chunks()
    source = "file"
    if documents is None:
        documents = parse_all_documents()
        source = "parsed"
    logger.info("travel chunks source=%s count=%d", source, len(documents))
    return tuple(documents)


@lru_cache(maxsize=1)
def load_countries() -> dict[str, str]:
    """{slug: 영어 국가명} 사전."""
    index = DATA_DIR / "_countries.json"
    if not index.exists():
        return {}
    countries = json.loads(index.read_text(encoding="utf-8"))
    return {country["slug"]: country["title"] for country in countries}
