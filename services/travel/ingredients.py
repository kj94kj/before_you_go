"""상비약 질문에서 "이 나라 안내에서 확인된 주의 성분"을 먼저 알려 주는 표. LLM은 부르지 않고 조회만 합니다.

FCDO 문서(226개국)에 이름이 적힌 약 성분은 몇 개뿐이라, 적힌 것만 약 종류와 함께 보여 줍니다.
적힌 성분이 없는 나라에는 외교부 해외안전여행을 안내합니다.

문서를 다시 받은 뒤에는 표가 문서와 아직 맞는지 확인합니다 (LLM·DB 불필요):
python -m services.travel.ingredients
"""
import re

from services.travel.country_names import display_name


# 성분 → (한국어 성분명, 한국인이 아는 약 종류, 문서에서 찾을 영어 표현)
INGREDIENTS = {
    "pseudoephedrine": ("슈도에페드린", "코감기약·종합감기약", r"pseudoephedrine"),
    "codeine": ("코데인", "기침약·진통제", r"codeine"),
    "diazepam": ("디아제팜", "신경안정제", r"diazepam"),
    "morphine": ("모르핀", "강한 진통제", r"morphine"),
    "cbd": ("CBD", "대마 성분 오일·크림", r"\bCBD\b|cannabidiol"),
    "cannabis_medicine": ("대마 성분 의약품", "의료용 대마·대마 오일", r"medicinal cannabis|cannabis-derived medication"),
}

# 나라별로 FCDO 문서에 이름이 적힌 성분 (2026-12-15 확인). 여기 없는 나라는 0개입니다.
# 금지인지, 신고나 처방전이 필요한지는 나라마다 달라서 표에 넣지 않고 답변 글에 맡깁니다.
BY_COUNTRY = {
    "armenia": ["cbd"],
    "bahrain": ["cbd"],
    "georgia": ["codeine"],
    "hong-kong": ["cbd"],
    "indonesia": ["cbd", "cannabis_medicine"],
    "japan": ["pseudoephedrine", "codeine"],
    "nepal": ["cbd"],
    "new-zealand": ["codeine"],
    "russia": ["cbd"],
    "taiwan": ["cannabis_medicine"],
    "tanzania": ["cbd"],
    "the-gambia": ["codeine", "diazepam"],
    "turkmenistan": ["morphine"],
    "united-arab-emirates": ["cbd"],
    "uzbekistan": ["codeine"],
}

# 상비약 질문인지 보는 단어. 약 이름이나 성분 이름을 직접 물을 때도 포함합니다.
MEDICINE_WORDS = re.compile(
    r"감기약|상비약|의약품|처방약|복용\s*약|수면제|진통제|약\s*(을|은|도)?\s*(반입|가져|들고|챙겨)"
    r"|기침약|수면유도제|지사제|멀미약|신경안정제|타이레놀|판콜|판피린|슈도에페드린|코데인|디아제팜|모르핀"
)

FOUND = (
    "이 나라 안내에서 확인된 주의 성분: {names}\n"
    "가져가는 약에 이 성분이 있는지 포장의 성분표를 확인해 보세요."
)
NOT_FOUND = (
    "이 나라 안내에는 따로 적힌 주의 성분이 없어요. "
    "더 알아보고 싶다면 외교부 해외안전여행에서 한 번 더 확인할 수 있어요."
)


def label(key: str) -> str:
    name, kind, _ = INGREDIENTS[key]
    return f"{name}({kind})"


def ingredient_notes(question: str, country_slugs: list[str]) -> list[str]:
    """상비약 질문이면 나라마다 하나씩. 상비약 질문이 아니면 빈 목록."""
    if not MEDICINE_WORDS.search(question):
        return []
    notes = []
    for slug in country_slugs:
        keys = BY_COUNTRY.get(slug)
        note = FOUND.format(names=", ".join(label(key) for key in keys)) if keys else NOT_FOUND
        # 두 나라를 함께 물으면 "이 나라"가 어디인지 알 수 없어서 이름을 앞에 붙입니다.
        notes.append(f"{display_name(slug)}: {note}" if len(country_slugs) > 1 else note)
    return notes


def scan(documents) -> dict[str, list[str]]:
    """문서에 실제로 나오는 성분을 나라별로 모읍니다. BY_COUNTRY 가 낡았는지 확인하는 데 씁니다."""
    found: dict[str, set[str]] = {}
    for doc in documents:
        for key, (_, _, pattern) in INGREDIENTS.items():
            if re.search(pattern, doc.page_content, re.IGNORECASE):
                found.setdefault(doc.metadata["country_slug"], set()).add(key)
    return {slug: [key for key in INGREDIENTS if key in keys] for slug, keys in sorted(found.items())}


if __name__ == "__main__":
    from services.travel.parse import load_all_documents

    current = scan(load_all_documents())
    changed = [slug for slug in sorted({*current, *BY_COUNTRY}) if current.get(slug) != BY_COUNTRY.get(slug)]
    for slug in changed:
        print(f"{slug}: 표 {BY_COUNTRY.get(slug, [])} → 문서 {current.get(slug, [])}")
    print("표와 문서가 다릅니다. BY_COUNTRY 를 고쳐 주세요." if changed else "표와 문서가 같습니다.")
