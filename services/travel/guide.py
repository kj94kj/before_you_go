"""추천 질문 가이드: 여행자가 자주 문제 되는 9개 주제와 주제별 고정 안내.

화면(GET /travel/guide)과 평가셋(travel_eval_cases.py)이 같은 질문 문구를 쓰도록 여기 한 곳에 둡니다.
세부 키워드(keywords)는 화면에만 보여 주고 질문 문구에는 넣지 않습니다. "(사원 복장, 라마단, 껌·무단횡단)"처럼
질문에 나열하면, 답변 LLM이 문서에 없는 항목까지 하나씩 지어내서 답했습니다(예: "태국에서는 껌을 씹는 것이 불법").

질문 문구를 "~와 관련해 알아야 할 것"처럼 넓게 바꿔 비교해 보았습니다 (data/guide_wording_compare.json).
영어 검색어는 넓어지지 않았고, 답변만 흐려졌습니다 (대만 담배: 문서에 없는 흡연 규정을 지어냄,
태국 술: 메탄올 경고가 빠지고 흡연 내용이 섞임). 그래서 무엇을 묻는지 분명한 문구를 씁니다.
마약만 넓은 문구가 문단을 하나씩 더 찾아서 그대로 두었고, 이전 문구는 NARROW_QUESTIONS 에 있습니다
(환경변수 TRAVEL_GUIDE_WORDING=narrow 로 되돌립니다).
"""
import os
import re

from dotenv import load_dotenv

from services.travel.driving_license import DRIVING_WORDS, convention_1968
from services.travel.country_names import display_name
from services.travel.mofa import embassy_contact

SOURCE_URL = "https://www.0404.go.kr"

# (id, 주제 이름, 화면에 보여 줄 키워드, 질문 문구). {country} 자리에 나라 이름이 들어갑니다.
TOPICS = [
    # 비자는 영국 문서(영국 국민 기준)가 아니라 외교부 데이터로 답해야 합니다. 질문 문구에 "비자"가 있어
    # generation.mofa_topics 가 외교부 입국허가요건으로 보냅니다. 틀리면 입국을 못 하는 주제라 맨 앞에 둡니다.
    {
        "id": "visa",
        "title": "비자·입국",
        "keywords": ["비자 필요 여부", "무비자 체류 기간", "전자여행허가"],
        "question": "{country}의 비자와 입국 조건",
    },
    {
        "id": "vape",
        "title": "전자담배·담배",
        "keywords": ["전자담배 반입·사용", "흡연 구역", "담배 반입 한도"],
        "question": "{country}의 전자담배·담배 반입과 사용 규정",
    },
    {
        "id": "medicine",
        "title": "상비약 반입",
        "keywords": ["감기약", "처방약", "반입 금지 성분"],
        "question": "{country}의 상비약·처방약 반입 규정",
    },
    {
        "id": "alcohol",
        "title": "술",
        "keywords": ["공공장소 음주", "판매 시간 제한", "음주 가능 나이", "이슬람 국가 규정"],
        "question": "{country}의 술 관련 규정과 주의할 점",
    },
    {
        "id": "drugs",
        "title": "마약·대마",
        "keywords": ["대마", "마약 처벌", "현지 합법이어도 한국 기준 처벌"],
        "question": "{country}에서 마약·대마와 관련해 알아야 할 것",
    },
    {
        "id": "driving",
        "title": "운전",
        "keywords": ["국제면허 인정 여부", "우측·좌측 통행", "음주운전 기준"],
        "question": "{country}의 운전 규정과 주의할 점",
    },
    {
        "id": "photo",
        "title": "사진·드론",
        "keywords": ["군사시설", "공항", "정부 건물 촬영 금지", "드론"],
        "question": "{country}의 사진 촬영·드론 규정과 주의할 점",
    },
    {
        "id": "manners",
        "title": "복장·종교·공공 예절",
        "keywords": ["사원 복장", "라마단 기간 행동", "껌·무단횡단·쓰레기 벌금"],
        "question": "{country}의 복장·종교·공공장소 예절에서 주의할 점",
    },
    {
        "id": "safety",
        "title": "치안·사기",
        "keywords": ["관광객 대상 사기", "위험 지역", "소매치기"],
        "question": "{country}의 치안과 관광객 대상 사기, 위험 지역",
    },
]

# 넓은 문구를 쓰는 주제의 이전 문구입니다.
NARROW_QUESTIONS = {
    "drugs": "{country}의 마약·대마 규정과 처벌",
}

# 되돌리기: .env 나 서버 환경변수에 TRAVEL_GUIDE_WORDING=narrow 를 넣고 서버를 다시 켭니다.
load_dotenv()
if os.getenv("TRAVEL_GUIDE_WORDING", "broad").strip().lower() == "narrow":
    for _topic in TOPICS:
        _topic["question"] = NARROW_QUESTIONS.get(_topic["id"], _topic["question"])

# 첫 화면에서 바로 고를 수 있는 나라. 그 밖의 나라는 직접 적습니다.
COUNTRIES = ["일본", "태국", "베트남", "대만", "홍콩", "싱가포르", "라오스", "캄보디아", "인도", "호주", "멕시코"]


def question_for(topic_id: str, country: str) -> str:
    topic = next(topic for topic in TOPICS if topic["id"] == topic_id)
    return topic["question"].format(country=country)


# FCDO 문서는 영국 기준이라 한국 법 이야기가 없습니다. (상비약 안내는 ingredients.py)
# 그 빈자리는 LLM이 지어내지 않도록 고정 문구로 알리고 외교부로 안내합니다.
# 답변 글에 섞지 않고 따로 보내서, 근거 일치도 채점과 다음 질문의 맥락에 들어가지 않게 합니다.
DRIVING_NOTICE = (
    "운전면허를 인정하는지, 어떤 국제운전면허증이 필요한지는 면허를 발급한 나라에 따라 다릅니다. "
    "한국에서 발급받은 면허로 운전할 수 있는지는 출발 전에 {where}에서 확인하세요."
)
DRIVING_WHERE = f"방문할 나라의 대사관이나 외교부 해외안전여행({SOURCE_URL})"

# 한국 면허 표에 없고, FCDO 문서에 협약 연도가 적힌 나라 (driving_license.convention_1968)
CONVENTION_NOTICES = {
    "only": (
        "{name}: 한국에서 발급하는 국제운전면허증(1949년 협약)으로는 운전할 수 없습니다. "
        "현지 면허가 필요한지 {where}에서 확인하세요."
    ),
    "needs": (
        "{name}: 문서에는 1968년 협약 국제운전면허증이 필요하다고 나옵니다. 한국에서 발급하는 것은 1949년 협약이라 "
        "인정되지 않을 수 있으니, 출발 전에 {where}에서 확인하세요."
    ),
}

NOTICES = [
    (
        re.compile(r"마약|대마|마리화나|cannabis|weed", re.IGNORECASE),
        "대마나 마약이 현지에서 합법이더라도 귀국한 뒤 한국 법에 따라 처벌받을 수 있습니다. "
        "이 안내는 위 문서가 아니라 일반 안내이며, 자세한 내용은 "
        f"외교부 해외안전여행({SOURCE_URL})에서 확인하세요.",
    ),
    (
        # 한국 면허 표(driving_license.py)로 답한 나라에는 같은 말이 되므로 붙이지 않습니다.
        DRIVING_WORDS,
        DRIVING_NOTICE.format(where=DRIVING_WHERE),
    ),
]


def notices_for(question: str, unlisted: list[str] | None = None) -> list[str]:
    """unlisted: 물어본 나라 가운데 한국 면허 표에 없는 나라. 빈 목록이면 운전 안내를 붙이지 않습니다."""
    notices = []
    for words, text in NOTICES:
        if not words.search(question):
            continue
        if words is DRIVING_WORDS and unlisted is not None:
            notices.extend(driving_notices(unlisted))
            continue
        notices.append(text)
    return notices


def driving_notices(country_slugs: list[str]) -> list[str]:
    notices = []
    others = []
    for slug in country_slugs:
        found = convention_1968(slug)
        if found:
            notices.append(CONVENTION_NOTICES[found[0]].format(name=display_name(slug), where=embassies_for([slug])))
        else:
            others.append(slug)
    if others:
        notices.append(DRIVING_NOTICE.format(where=embassies_for(others)))
    return notices


def embassies_for(country_slugs: list[str]) -> str:
    """면허를 물어볼 곳: 그 나라에 있는 한국 공관. 공관이 없는 나라가 섞여 있으면 일반 안내도 덧붙입니다."""
    contacts = [embassy_contact(slug) for slug in country_slugs]
    places = [contact for contact in contacts if contact]
    if None in contacts:
        places.append(DRIVING_WHERE)
    return ", ".join(places)


# 질문이 묻는 것(가운데)이 검색된 문서(오른쪽)에 한 번도 나오지 않는 경우를 코드로 확인합니다.
# "대만의 전자담배·담배 규정"처럼 담배 내용만 있는 문서를 받으면, 답변 LLM이 전자담배 부분을
# 지어내서("합법적으로 판매되고 사용될 수 있지만") 답한 적이 있습니다. 대만 문서에는 전자담배 내용이 없습니다.
VAPE = "전자담배"
DOC_TERMS = [
    (VAPE, re.compile(r"전자\s*담배|베이프|아이코스|궐련형|vape", re.IGNORECASE),
     re.compile(r"vap(e|ing|ori[sz]er)|e-cigarette|electronic cigarette|heated tobacco", re.IGNORECASE)),
    ("사진 촬영", re.compile(r"사진|촬영"), re.compile(r"photo|camera|filming|\bimages?\b", re.IGNORECASE)),
    ("드론", re.compile(r"드론|drone", re.IGNORECASE), re.compile(r"drone|radio-controlled", re.IGNORECASE)),
    ("술", re.compile(r"(?<![가-힣])술|음주|주류"), re.compile(r"alcohol|drink|liquor", re.IGNORECASE)),
    ("마약·대마", re.compile(r"마약|대마"), re.compile(r"drug|cannabis|narcotic", re.IGNORECASE)),
    ("복장", re.compile(r"복장|옷차림"), re.compile(r"\bdress|cloth|attire|shorts|skirt|shoulders", re.IGNORECASE)),
    ("종교", re.compile(r"종교|사원|라마단"),
     re.compile(r"religio|temple|mosque|ramadan|church|buddh|islam|muslim", re.IGNORECASE)),
]
MISSING_NOTE = (
    "[확인] 위 참고 문서에는 {topics}에 대한 내용이 없습니다. "
    "이 주제는 '{topics}에 대한 내용은 이 문서에서 확인할 수 없습니다' 한 문장만 쓰고, 허용·금지 여부를 추측하지 마세요. "
    "질문의 나머지 부분에 답할 내용이 참고 문서에 있으면 그 부분은 평소처럼 인용 번호와 함께 답하세요."
)
# 전자담배가 문서에 없을 때 따로 띄우던 "함께 확인할 점" 상자는 없앴습니다. 보류 안내와 같은 말이 두 번 나왔고,
# 답변이 나올 때는 위 MISSING_NOTE 때문에 답변 글 안에 "확인할 수 없습니다" 한 문장이 이미 들어갑니다.


# ── 담배·술 버튼의 단계 검색 ────────────────────────────────────────────
# 버튼 질문은 한 주제를 넓게 묻는데, LLM이 만든 영어 검색어 하나로는 그 주제의 문단을 놓쳤습니다.
# (일본 담배: 검색어가 "tobacco vaping e-cigarettes"라서 "Smoking in public places" 문단 대신 약·예방접종 문단이 뽑힘)
# 그래서 버튼마다 검색어를 미리 정해 두고 차례로 모두 검색합니다. 검색어는 FCDO 문서의 실제 소제목에서 골랐습니다.
# 각 검색에서 주제 단어(words)가 실제로 들어 있는 문단만 받고, 하나도 없으면 그 나라 문서 전체에서 단어로 찾습니다.
# 그래도 없으면 LLM에 넘기지 않고 "문서에 없음"으로 답합니다 (retrieval.staged_retrieve, generation.prepare).
# 담배와 전자담배는 한 주제로 봅니다. 담배를 묻는 사람은 전자담배 규정도 알아야 하기 때문입니다.
# "smoke"만으로는 연무(smoke haze)나 산불 연기("Smoke can accumulate", 호주 Bushfires) 문단이 걸려서 뺐습니다.
# 흡연 문단에는 smoking 이 함께 나옵니다.
TOBACCO_WORDS = re.compile(
    r"smoking|smokers?\b|tobacco|cigar|\bvap(e|es|ing)\b|vaporis|vaporiz"
    r"|e-cigarette|shisha",
    re.IGNORECASE,
)
# "drink"만으로는 "drinking water"(수돗물) 문단이 걸려서 술을 뜻하는 표현만 씁니다.
ALCOHOL_WORDS = re.compile(
    r"alcohol|liquor|methanol|drink[- ]spiking|spiked\s+drinks?|drinking\s+age|\bdrunk", re.IGNORECASE
)
STAGED = {
    "vape": {
        "name": "담배·전자담배",
        "words": TOBACCO_WORDS,
        "queries": [
            # 1) 전자담배 금지·반입  2) 흡연 금지 구역과 벌금·과태료  3) 담배 반입 한도
            "e-cigarettes vapes vaping heated tobacco ban illegal to bring possess use",
            "smoking ban smoking in public places designated areas fine penalty",
            "taking cigarettes tobacco into the country customs allowance",
        ],
    },
    "alcohol": {
        "name": "술",
        "words": ALCOHOL_WORDS,
        "queries": [
            # 1) 음주 법과 벌금·과태료  2) 판매 시간·금주일·지역 제한  3) 술 관련 안전
            "alcohol laws and bans drinking in public legal drinking age fine penalty arrest",
            "alcohol sale restricted hours dry days Ramadan licence prohibited states",
            "methanol poisoning drink spiking counterfeit alcohol",
        ],
    },
}
TOPIC_ABSENT = "참고한 공식 여행 안내의 {country} 문서 전체를 확인했지만 {topic}에 대해 적힌 내용이 없어요."


def staged_topic(question: str) -> dict | None:
    """담배·술 버튼이 보낸 질문이면 그 주제의 단계 검색 설정. 직접 쓴 질문은 None (기존 검색 그대로).

    끄기: 환경변수 TRAVEL_STAGED_SEARCH=off
    """
    if os.getenv("TRAVEL_STAGED_SEARCH", "on").strip().lower() == "off":
        return None
    for topic in TOPICS:
        if topic["id"] not in STAGED:
            continue
        wordings = [topic["question"], NARROW_QUESTIONS.get(topic["id"], topic["question"])]
        if any(question.strip().endswith(wording.replace("{country}", "")) for wording in wordings):
            return STAGED[topic["id"]]
    return None


def missing_topics(question: str, documents) -> list[str]:
    """질문은 묻는데 검색된 문서 어디에도 나오지 않는 주제 이름."""
    text = "\n".join(doc.page_content for doc in documents)
    return [
        name for name, asked, in_document in DOC_TERMS
        if asked.search(question) and not in_document.search(text)
    ]
