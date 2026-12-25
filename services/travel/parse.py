"""저장된 Content API JSON을 소제목(h2/h3) 단위 Document로 변환합니다.

여행 권고 문서는 "Laws and cultural differences > Smoking and e-cigarette bans"처럼
소제목 하나가 하나의 주제라서, 글자 수로 자르기보다 소제목 단위로 자르는 편이
검색 결과와 인용이 훨씬 깔끔합니다. 너무 긴 소제목만 한 번 더 나눕니다.
"""
import json
import re
from functools import lru_cache
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

from bs4 import BeautifulSoup
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from services.travel.fetch import DATA_DIR
from services.travel.once import once


SITE = "https://www.gov.uk"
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


# 서버 시작 때의 준비(warmup.py)와 첫 질문이 겹쳐도 한 번만 읽습니다.
@once
def load_all_documents() -> tuple[Document, ...]:
    documents = []
    for path in load_country_files():
        data = json.loads(path.read_text(encoding="utf-8"))
        documents.extend(parse_country(data))
    return tuple(documents)


@lru_cache(maxsize=1)
def load_countries() -> dict[str, str]:
    """{slug: 영어 국가명} 사전."""
    index = DATA_DIR / "_countries.json"
    if not index.exists():
        return {}
    countries = json.loads(index.read_text(encoding="utf-8"))
    return {country["slug"]: country["title"] for country in countries}
