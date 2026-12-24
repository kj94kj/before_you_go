"""담배·술·마약 문단의 한국어 번역. 미리 번역해서 data/translations/travel_ko.json 에 저장해 둡니다.

답변 LLM(gpt-4o-mini)은 영어 문단을 읽고 요약하면서 번역했는데, 그 과정에서 조건이 빠지고 용어가 틀렸습니다
(싱가포르 술: "밤 10시 30분~아침 7시" 조건이 떨어짐, street touts → "거리 판매자").
번역만 따로 시키면 조건과 숫자는 지켜서(40문단 시험: 문장 271개 중 252개 정확, 숫자는 모두 정확),
번역을 미리 해 두고 답변 LLM에는 한국어 문단을 넘깁니다. 틀린 번역은 저장된 파일에서 한 번 고치면 됩니다.

- 검색과 화면의 출처는 영어 원문 그대로입니다. 번역은 LLM에 넘기는 글에만 씁니다.
- 원문이 바뀌면(source_hash 가 다르면) 번역을 쓰지 않고 영어 원문을 넘깁니다.
- 끄기: 환경변수 TRAVEL_USE_TRANSLATION=off
번역 실행은 translate_travel.py 가 합니다.
"""
import hashlib
import json
import os
import re
from functools import lru_cache
from pathlib import Path

FILE = Path("data/translations/travel_ko.json")

# 시험에서 gpt-4o-mini 와 gpt-4o 가 모두 틀리거나 영어 그대로 둔 용어입니다.
GLOSSARY = {
    "drink spiking / spiked drinks": "음료에 몰래 약물을 타는 것 / 약물을 탄 음료",
    "street touts": "호객꾼",
    "vape, vapes, vaping": "전자담배, 전자담배 사용",
    "e-cigarettes": "전자담배",
    "e-liquid": "전자담배 액상",
    "pod": "전자담배 팟(카트리지)",
    "heat-not-burn, heated tobacco": "궐련형 전자담배",
    "shisha": "시샤(물담배)",
    "caning": "태형",
    "on-the-spot fine": "현장에서 부과하는 벌금",
    "public intoxication, drunk in public": "공공장소에서 술에 취한 상태",
    "drunk and incapable": "술에 취해 몸을 가누지 못하는 상태",
    "herbal highs": "허브 성분의 환각 제품",
    "methanol poisoning": "메탄올 중독",
    "counterfeit alcohol": "가짜 술",
    "more than 200 (more than N)": "200 초과 (N 초과. 'N 이상'으로 쓰지 않기)",
    "N times the value": "가액의 N배",
    "including possession": "소지를 포함해",
}

PROMPT = (
    "다음 영어 여행 안내 문단을 한국어로 번역하세요. 요약하지 말고 모든 문장을 빠짐없이, 한 줄에 한 문장씩 옮기세요. "
    "목록은 항목마다 한 줄로 옮기세요. 부정(하지 마라), 조건(시간·날짜·장소·대상), 처벌, 숫자, 금액 단위는 "
    "원문 그대로 두세요. 문장 끝에 붙은 설명(where…, near to…, by…)도 빠뜨리지 마세요. "
    "설명이나 의견을 덧붙이지 마세요. 영어 단어를 그대로 남기지 말고(지명, 기관 이름, 상표는 예외) 한국어로 옮기세요.\n"
    "목록 항목이 'not A-ing or B-ing' 꼴이면 not 은 A 에만 걸립니다. "
    "예: 'not leaving drinks unattended or asking a trusted friend to keep an eye on your drink' → "
    "'음료를 두고 자리를 비우지 마세요. 비워야 하면 믿을 수 있는 친구에게 지켜봐 달라고 하세요.'\n"
    "모든 문장과 목록 항목은 '~합니다', '~하세요', '~하지 마세요'처럼 완전한 문장으로 끝내세요. '~하기', '~않기'로 끝내지 마세요. "
    "원문에 없는 말(처벌 방법, 장소, 이유)을 덧붙이지 마세요.\n"
    "아래 용어는 정해진 표현으로 옮기세요.\n"
    + "\n".join(f"- {english} → {korean}" for english, korean in GLOSSARY.items())
)

# 'not A-ing or B-ing' 꼴의 문장이 있는 문단. gpt-4o-mini 가 번역만 시켜도 뜻을 뒤집어서 더 큰 모델로 번역합니다.
AMBIGUOUS_NOT_OR = re.compile(r"\bnot\s+\w+ing\b[^.\n]*\bor\s+\w+ing\b", re.IGNORECASE)
# 번역에 영어로 남아 있으면 안 되는 용어
LEFT_IN_ENGLISH = re.compile(r"\b(vapes?|vaping|e-liquid|spiking|touts?|caning)\b", re.IGNORECASE)


def body_of(page_content: str) -> str:
    """문단 본문. page_content 의 첫 줄은 "나라 - 부분 - 소제목" 머리글입니다."""
    return page_content.split("\n", 1)[-1]


def source_hash(page_content: str) -> str:
    return hashlib.sha256(body_of(page_content).encode("utf-8")).hexdigest()[:16]


def numbers_in(text: str) -> set[str]:
    return set(re.findall(r"\d+", text.replace(",", "")))


def problems(english: str, korean: str) -> list[str]:
    """저장하기 전에 코드로 확인하는 것. 문제가 없으면 빈 목록."""
    found = []
    letters = re.findall(r"[A-Za-z가-힣]", korean)
    hangul = re.findall(r"[가-힣]", korean)
    if not letters or len(hangul) / len(letters) < 0.6:
        found.append("english")  # 번역하지 않고 영어로 돌려준 경우 (gpt-4o 가 12문단 중 2문단에서 그랬습니다)
    if len(korean) < len(english) * 0.3:
        found.append("short")  # 문장이 빠졌을 가능성
    missing = numbers_in(english) - numbers_in(korean)
    if missing:
        found.append("numbers:" + ",".join(sorted(missing)))
    if LEFT_IN_ENGLISH.search(korean):
        found.append("term")
    return found


@lru_cache(maxsize=1)
def load() -> dict:
    if not FILE.exists():
        return {}
    return json.loads(FILE.read_text(encoding="utf-8"))


def korean_for(doc) -> str | None:
    """이 문단의 저장된 번역. 없거나, 원문이 바뀌었거나, 꺼져 있으면 None."""
    if os.getenv("TRAVEL_USE_TRANSLATION", "on").strip().lower() == "off":
        return None
    item = load().get(doc.metadata.get("chunk_id"))
    if not item or item.get("source_hash") != source_hash(doc.page_content):
        return None
    # 검사에 걸려 저장하지 않은 문단은 ko 가 없습니다. 그때는 영어 원문을 씁니다.
    return item.get("ko")
