"""GOV.UK Content API에서 FCDO 해외여행 권고 문서를 내려받아 JSON으로 저장합니다.

HTML을 긁는 대신 Content API를 쓰면 국가별 문서가
details.parts[] (slug, title, body HTML) 구조로 정리되어 내려옵니다.
"""
import json
import time
from pathlib import Path

import httpx


API_BASE = "https://www.gov.uk/api/content"
INDEX_PATH = "/foreign-travel-advice"
DATA_DIR = Path("data/travel_advice")


def fetch_country_list(client: httpx.Client) -> list[dict]:
    response = client.get(f"{API_BASE}{INDEX_PATH}")
    response.raise_for_status()

    children = response.json()["links"]["children"]

    return sorted(
        (
            {
                "slug": child["base_path"].rsplit("/", 1)[-1],
                "title": child["title"],
            }
            for child in children
        ),
        key=lambda country: country["slug"],
    )


def fetch_country(client: httpx.Client, slug: str) -> dict:
    response = client.get(f"{API_BASE}{INDEX_PATH}/{slug}")
    response.raise_for_status()
    return response.json()


def download_all(only: list[str] | None = None, delay: float = 0.2):
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    with httpx.Client(timeout=30, follow_redirects=True) as client:
        countries = fetch_country_list(client)

        (DATA_DIR / "_countries.json").write_text(
            json.dumps(countries, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        targets = [
            country for country in countries
            if not only or country["slug"] in only
        ]

        for i, country in enumerate(targets, start=1):
            data = fetch_country(client, country["slug"])

            (DATA_DIR / f"{country['slug']}.json").write_text(
                json.dumps(data, ensure_ascii=False),
                encoding="utf-8",
            )

            print(f"[{i}/{len(targets)}] {country['slug']}")
            time.sleep(delay)
