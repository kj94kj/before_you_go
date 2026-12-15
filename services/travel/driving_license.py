"""한국 운전면허로 그 나라에서 운전할 수 있는지 알려 주는 나라별 표. LLM은 부르지 않고 조회만 합니다.

FCDO 문서의 면허 이야기는 영국 면허 기준이라 한국 면허에는 맞지 않습니다
(예: "UK photocard driving licence로 프랑스에서 운전할 수 있다").
그 부분만 한국도로교통공단 목록으로 바꿔 줍니다. 운전 질문이면 이 표의 값을 참고 문서 1번으로 넣고,
현지 교통 규칙은 그대로 FCDO 문서로 답합니다.

나라는 네 가지로 나뉩니다.
1. 영문운전면허증 인정: ENGLISH_OK (주마다 다른 나라는 ENGLISH_REGIONS)
2. 국제운전면허증 사용 가능: IDP_OK (1과 겹칠 수 있음)
3. 둘 다 안 되고 현지 면허가 필요: LOCAL_ONLY (재외공관 공지로 확인한 나라만)
4. 어느 목록에도 없음: 표에 없는 나라. "안 된다"는 뜻이 아니므로 값을 만들지 않고 대사관 확인을 안내합니다.
   다만 FCDO 문서가 1949년 협약 국제면허를 받지 않는다고 적은 나라는 한국 것(1949년 협약)도 안 된다고 답합니다(convention_1968).

목록 갱신: 아래 세 주소를 다시 보고 표와 날짜를 고칩니다.
"""
import re
from functools import lru_cache

from langchain_core.documents import Document

from services.travel.country_names import display_name
from services.travel.parse import load_all_documents


ENGLISH_URL = "https://www.safedriving.or.kr/diGuide/selectDiGuide20.do"  # '영문운전면허증 인정국가 보기'
IDP_URL = "https://www.safedriving.or.kr/diGuide/selectDiGuide25.do"  # '국제운전면허증 사용국가 및 유의사항'
ENGLISH_AS_OF = "2026-11-18"  # 공단이 적은 기준일
CHECKED_AT = "2026-12-15"  # 두 목록과 재외공관 공지를 확인한 날 (국제면허 목록에는 기준일이 없음)
SOURCE_NAME = "한국도로교통공단"
SECTION = "한국 운전면허 인정 여부 (한국도로교통공단·재외공관)"
LICENSE_NOTICE = "한국 면허 기준 출처: 한국도로교통공단 안전운전 통합민원, 외교부 재외공관 공지."

# 영문운전면허증(국문 면허증 뒷면 영문)과 여권만으로 단기간 운전할 수 있는 나라
ENGLISH_OK = set("""
naoero new-zealand timor-leste marshall-islands federated-states-of-micronesia brunei singapore kiribati
tonga tuvalu fiji palau philippines australia vanuatu
nicaragua dominica st-kitts-and-nevis the-bahamas belize antigua-and-barbuda el-salvador costa-rica cuba
trinidad-and-tobago panama peru jamaica
greece denmark latvia luxembourg liechtenstein montenegro belgium cyprus switzerland sweden slovakia ireland
estonia croatia turkey portugal finland iceland
lebanon bahrain yemen israel oman
nigeria mauritius mozambique seychelles sierra-leone algeria central-african-republic chad cameroon rwanda liberia
""".split())

# 일부 주에서만 영문운전면허증을 인정하는 나라
ENGLISH_REGIONS = {
    "usa": "매사추세츠, 메인, 애리조나, 뉴욕, 코네티컷, 노스캐롤라이나, 일리노이, 아이오와, 오하이오, 켄터키, "
           "미네소타, 미주리, 위스콘신, 네브래스카, 노스다코타, 사우스다코타, 미시간, 알래스카, 네바다, 뉴멕시코, "
           "캘리포니아, 콜로라도, 유타, 와이오밍, 펜실베이니아, 델라웨어, 텍사스, 메릴랜드, 버지니아, 워싱턴DC, "
           "웨스트버지니아, 괌, 북마리아나(사이판)",
    "canada": "서스캐처원, 브리티시컬럼비아, 앨버타, 퀘벡, 노바스코샤, 뉴브런즈윅, 뉴펀들랜드래브라도, "
              "프린스에드워드아일랜드, 온타리오, 매니토바, 유콘, 노스웨스트",
    "mexico": "멕시코시티, 멕시코주, 누에보레온, 킨타나로오(칸쿤), 바하칼리포르니아, 두랑고, 과나후아토, 미초아칸, "
              "모렐로스, 치와와, 나야리트, 소노라, 케레타로, 할리스코",
}

# 한국에서 발급한 국제운전면허증을 쓸 수 있는 나라 (제네바협약, 대만·베트남 약정, 그 밖에 공단이 확인한 나라)
IDP_OK = set("""
new-zealand laos malaysia bangladesh brunei sri-lanka singapore australia india japan cambodia kyrgyzstan thailand
papua-new-guinea fiji philippines hong-kong macao taiwan vietnam timor-leste bhutan pakistan
guatemala dominican-republic usa barbados venezuela argentina haiti ecuador jamaica chile canada cuba
trinidad-and-tobago paraguay peru guyana grenada nicaragua belize st-lucia st-vincent-and-the-grenadines
el-salvador uruguay bolivia
greece netherlands norway denmark russia romania luxembourg lithuania liechtenstein monaco montenegro malta belgium
bulgaria cyprus san-marino serbia sweden spain slovakia slovenia iceland ireland albania austria italy georgia
czechia croatia turkey portugal poland france finland hungary estonia germany latvia north-macedonia switzerland
armenia azerbaijan kosovo
ghana namibia nigeria south-africa niger lebanon lesotho rwanda madagascar malawi mali morocco bahrain benin botswana
burkina-faso senegal syria sierra-leone united-arab-emirates algeria jordan uganda israel egypt
central-african-republic zimbabwe cote-d-ivoire democratic-republic-of-the-congo togo tunisia the-gambia guinea
guinea-bissau mauritius burundi sao-tome-and-principe seychelles iran chad cape-verde kenya tanzania kuwait
""".split())
# 공단 목록에는 있지만 재외공관 공지가 달라서 IDP_OK에서 뺀 나라: 잠비아, 콩고공화국(아래 LOCAL_ONLY),
# 카메룬("국제운전면허증만으로는 효력이 보장되지 않는다", 영문운전면허증은 인정).

# 둘 다 안 된다고 재외공관이 밝힌 나라. (답에 쓸 설명, 공지 주소)
LOCAL_ONLY = {
    "china": ("중국은 국제도로교통협약 미가입국이라 국제운전면허증이 있어도 운전할 수 없습니다.",
              "https://www.mofa.go.kr/cn-shanghai-ko/brd/m_25714/view.do?seq=1346709"),
    "zambia": ("한국에서 발급받은 국제운전면허증으로 운전할 수 없고, 한국 면허증을 잠비아 면허증으로 교환해야 합니다.",
               "https://overseas.mofa.go.kr/zw-ko/brd/m_10460/view.do?seq=1339689"),
    "congo": ("콩고공화국에서 발급한 면허가 있어야 한다고 안내합니다. 국제운전면허증만으로는 운전하지 못할 수 있습니다.",
              "https://cd.mofa.go.kr/cd-ko/brd/m_10662/view.do?seq=1346755"),
    "samoa": ("한국에서 발급받은 국제운전면허증을 쓸 수 없습니다.",
              "https://overseas.mofa.go.kr/nz-ko/brd/m_1772/view.do?seq=1345797"),
}

# 면허증 말고도 필요한 절차·서류, 또는 여행 중에 걸릴 만큼 짧은 기간 제한 (공단이 연결해 둔 재외공관 공지).
# 한국 자료와 FCDO 문서가 서로 다르게 말하는 나라(알바니아, 모로코, 엘살바도르)도 여기서 밝힙니다.
EXTRA = {
    "albania": "영국 외교부는 1949년 협약 국제운전면허증을 더는 받지 않는다고 안내합니다. 한국 것도 1949년 협약이므로 출발 전에 "
               "대사관에 확인해야 합니다.",
    "armenia": "국제운전면허증의 번역공증문도 함께 지참해야 합니다.",
    "azerbaijan": "국제운전면허증으로는 입국 후 1개월까지만 운전할 수 있습니다.",
    "bangladesh": "방글라데시 도로교통청(BRTA)의 배서 절차를 먼저 거쳐야 합니다.",
    "bolivia": "볼리비아 자동차협회(ACB)의 재승인 스탬프를 받아야 합니다.",
    "burkina-faso": "한국 운전면허증의 프랑스어 번역공증본도 함께 지참해야 합니다.",
    "cameroon": "영문운전면허증으로 입국일부터 최대 3개월 운전할 수 있습니다. 국제운전면허증만으로는 효력이 보장되지 않습니다.",
    "cote-d-ivoire": "한국 운전면허증의 프랑스어 번역공증본도 함께 지참해야 합니다.",
    "democratic-republic-of-the-congo": "국제운전면허증의 프랑스어 번역본도 함께 지참해야 합니다.",
    "el-salvador": "영국 외교부는 국제운전면허증을 받지 않는다고 안내합니다. 영문운전면허증을 준비하는 편이 안전합니다.",
    "germany": "단기 여행자는 국제운전면허증을 최대 90일 동안만 쓸 수 있습니다.",
    "grenada": "현지에서 수수료를 내고 등록해야 합니다.",
    "jordan": "공단은 주요르단 대한민국대사관에 확인하라고 안내합니다.",
    "kenya": "국제운전면허증은 입국일부터 90일 이내에만 쓸 수 있습니다.",
    "kyrgyzstan": "국제운전면허증의 러시아어 번역공증본도 함께 지참해야 합니다.",
    "laos": "영문운전면허증, 국제운전면허증, 여권을 모두 지참해야 합니다.",
    "morocco": "영국 외교부는 1949년 협약 국제운전면허증을 더는 받지 않는다고 안내합니다. 한국 것도 1949년 협약이므로 출발 전에 "
               "대사관에 확인해야 합니다.",
    "niger": "한국 운전면허증의 프랑스어 번역공증본도 함께 지참해야 합니다.",
    "pakistan": "국도·고속도로경찰청 관할 고속도로와 국도에서만 확인됐습니다. 도시 도로는 관할 교통당국에 확인해야 합니다.",
    "papua-new-guinea": "공단은 주파푸아뉴기니 대한민국대사관에 확인하라고 안내합니다.",
    "russia": "국제운전면허증의 번역공증문도 함께 지참해야 합니다.",
    "sri-lanka": "현지 기관이 발급하는 인정서(Covering Permit)를 받아야 합니다.",
    "st-lucia": "현지에서 방문자 운전허가증(최대 3개월)을 발급받는 제도가 있습니다.",
    "st-vincent-and-the-grenadines": "운전하기 전에 현지 면허 발급 기관에 등록해야 합니다.",
    "taiwan": "30일 이상 머물며 운전하려면 현지 공로감리기관에서 허가증을 받아야 합니다.",
    "thailand": "국제운전면허증은 입국일부터 최대 90일 동안만 쓸 수 있습니다.",
}

# 운전 질문인지 보는 단어. 음주운전 처벌만 묻는 질문은 빼고, 안내 카드(guide.py)도 같은 기준을 씁니다.
DRIVING_WORDS = re.compile(r"(?<!음주)(?<!음주 )운전|면허|렌터카|렌트카|오토바이|스쿠터")
MOTORCYCLE_WORDS = re.compile(r"오토바이|스쿠터|바이크")
MOTORCYCLE = (
    "오토바이: 보통면허(1종·2종)만 있으면 국제운전면허증의 허가 범위에 오토바이가 포함되지 않습니다. "
    "오토바이를 타려면 2종 소형면허가 있어야 합니다."
)

# 참고 문서 끝에 붙이는 지시. 표가 있는 나라의 운전 질문에만 넣어서 다른 질문의 프롬프트는 그대로입니다.
CONTEXT_NOTE = (
    "[확인] {numbers}은 한국에서 받은 면허에 대한 확정 정보입니다. 질문이 운전 규정이나 주의할 점을 폭넓게 묻더라도 "
    "답변은 반드시 다음 내용으로 시작하세요: \"{verdicts}\" 이어서 지참할 것을 쓰세요. {details}"
    "'자국 운전면허증으로 운전할 수 있다'거나 '영국 국민 기준'이라고 쓰지 마세요. "
    "그다음에는 나머지 문서에 실제로 적힌 운전 내용만 옮기세요. 제한 속도, 음주 기준, 안전벨트, 주차처럼 흔한 교통 규칙이라도 "
    "문서에 없으면 쓰지 말고, 적힌 내용이 적으면 짧게 끝내세요. 모든 문장 끝에 인용 번호를 붙이고, 붙일 번호가 없는 문장은 쓰지 마세요."
)


# 표의 글에 이 말이 있을 때만 CONTEXT_NOTE에 더하는 지시. 없는데도 쓰라고 하면 "오토바이도 국제면허가 필요하다"처럼 지어냅니다.
DETAILS = [
    ("추가로 확인할 점", "'추가로 확인할 점'의 내용도 함께 쓰세요. "),
    ("오토바이:", "'오토바이' 줄은 문장을 바꾸지 말고 그대로 옮기세요. "),
    ("현지 면허가 필요한지", "렌터카를 묻는 질문에도 한국 국제운전면허증으로는 운전할 수 없다는 점을 가장 먼저 밝히세요. "),
    ("현지 면허가 필요합니다", "영문운전면허증과 국제운전면허증이 둘 다 안 된다는 점을 먼저 밝히세요. "),
]

# 표가 있는 나라의 FCDO 문서에서 LLM에 넘기기 전에 빼는 문장: 영국 면허나 국제운전면허증(IDP)으로 운전할 수 있는지,
# 얼마 동안 되는지를 말하는 문장입니다. 남겨 두면 "1968년 버전 국제면허와 자국 면허가 필요하다"처럼 표와 다른 답을 섞어 씁니다.
UK_LICENSE = re.compile(
    r"\bUK\s+(?:photocard\s+)?(?:driving\s+)?licen[cs]e|\bIDPs?\b|international\s+driving\s+permit", re.IGNORECASE
)
# 영국 면허와 상관없이 맞는 문장 (렌터카 회사의 조건, 여행자 보험의 조건)
KEEP = re.compile(r"Hire\s+car\s+companies|travel\s+insurance")
# 바로 앞 문장을 뺐을 때 이어서 빼야 하는 문장 ("To continue driving, you must get an Australian licence …")
FOLLOW_UP = re.compile(r"(?:To\s+continue|After|For\s+(?:stays|a\s+longer)|If\s+you\s+stay)\b.*licen[cs]e", re.DOTALL)
SENTENCE_START = re.compile(r"(?<!\S)(?:You|If|The)\b")
LONG_SENTENCE = 250


def drop_uk_license(text: str) -> str:
    kept = []
    dropped = False
    for sentence in re.split(r"(?<=[.!?])(?=\s)", text):
        found = UK_LICENSE.search(sentence)
        if found and not KEEP.search(sentence):
            # 마침표 없는 제목이나 목록이 앞에 붙어 있으면 면허 이야기가 시작되는 곳부터 뺍니다.
            starts = [m.start() for m in SENTENCE_START.finditer(sentence, 0, found.start())]
            if starts:
                kept.append(sentence[:starts[-1]].rstrip())
            elif len(sentence) > LONG_SENTENCE:
                kept.append(sentence)
            dropped = True
        elif dropped and FOLLOW_UP.match(sentence.strip()):
            continue
        else:
            kept.append(sentence)
            dropped = False
    return "".join(kept)


def describe(slug: str, question: str = "") -> str | None:
    """표의 값을 짧은 한국어 문단으로. 표에 없는 나라는 None."""
    name = display_name(slug)

    if slug in LOCAL_ONLY:
        return (
            f"{name}: 영문운전면허증 인정국이 아니고 한국의 국제운전면허증으로도 운전할 수 없어 현지 면허가 필요합니다.\n"
            f"{LOCAL_ONLY[slug][0]}"
        )

    english, regions, idp = slug in ENGLISH_OK, ENGLISH_REGIONS.get(slug), slug in IDP_OK
    if not (english or regions or idp):
        return None

    if english and idp:
        lines = [f"{name}: 한국의 영문운전면허증 또는 국제운전면허증으로 운전할 수 있습니다. 둘 중 하나만 있으면 됩니다."]
    elif english:
        lines = [f"{name}: 한국의 영문운전면허증으로 운전할 수 있습니다."]
        if slug not in EXTRA:  # 카메룬은 목록에 있지만 공관 공지가 달라서 EXTRA의 설명으로 대신합니다.
            lines[0] += " 국제운전면허증 사용 가능 국가 목록에는 없습니다."
    elif regions and idp:
        lines = [f"{name}: 한국의 국제운전면허증으로 운전할 수 있습니다. 주마다 인정 범위가 달라 방문할 주의 규정을 확인해야 합니다."]
    elif regions:
        lines = [f"{name}: 한국의 영문운전면허증을 일부 주에서만 인정합니다. 국제운전면허증 사용 가능 국가 목록에는 없습니다."]
    else:
        lines = [f"{name}: 한국의 국제운전면허증이 필요합니다. 영문운전면허증 인정국이 아니어서 영문운전면허증만으로는 안 됩니다."]

    if regions:
        lines.append(f"영문운전면허증만으로 운전할 수 있는 지역: {regions}")
    if slug in EXTRA:
        lines.append(f"추가로 확인할 점: {EXTRA[slug]}")
    if english or regions:
        lines.append("영문운전면허증을 쓸 때 지참할 것: 영문운전면허증, 여권")
    if idp:
        lines.append("국제운전면허증을 쓸 때 지참할 것: 국제운전면허증, 한국 운전면허증, 여권 (발급일부터 1년 유효)")
    if MOTORCYCLE_WORDS.search(question):
        lines.append(MOTORCYCLE)
    return "\n".join(lines)


# 한국은 1949년 협약 국제운전면허증만 발급합니다. 표에 없는 나라는 FCDO 문서의 협약 연도로 한 번 더 봅니다.
NOT_1949 = re.compile(r"\b1949\b[^.]*\bnot\s+accepted\b")
NEEDS_1968 = re.compile(r"(?<!may )\b(?:need|must)\b[^.]*\b1968\b[^.]*\.")


@lru_cache(maxsize=None)
def convention_1968(slug: str) -> tuple[str, Document] | None:
    """표에 없는 나라의 (구분, 근거 문서). FCDO 문서에 해당 문장이 없으면 None.

    - "only": 1949년 협약은 받지 않는다고 적힌 나라. 한국 국제면허로는 운전할 수 없다고 답합니다.
    - "needs": 1968년 협약이 필요하다고만 적힌 나라. 태국·베트남처럼 문서에는 이렇게 적혀 있어도
      한국 국제면허를 받는 나라가 많아서, 안 된다고 하지 않고 인정되지 않을 수 있다고만 알립니다.
    """
    if describe(slug):
        return None
    found = None
    for doc in load_all_documents():
        if doc.metadata["country_slug"] != slug:
            continue
        if NOT_1949.search(doc.page_content):
            return "only", doc
        sentence = NEEDS_1968.search(doc.page_content)
        if sentence and "1949" not in sentence.group():
            found = found or ("needs", doc)
    return found


def rejected_document(slug: str) -> Document | None:
    """1949년 협약을 받지 않는 나라의 참고 문서. 출처는 그렇게 적힌 FCDO 문서입니다."""
    kind, doc = convention_1968(slug) or (None, None)
    if kind != "only":
        return None
    name = display_name(slug)
    return Document(
        page_content=(
            f"{name}: 한국에서 발급하는 국제운전면허증(1949년 협약)으로는 운전할 수 없습니다. "
            "현지 면허가 필요한지 대사관에서 확인하세요.\n"
            f"{name}에서는 1968년 협약 국제운전면허증만 받고, 1949년 협약 국제운전면허증은 더 이상 받지 않습니다."
        ),
        metadata={
            **doc.metadata,
            "country": name,
            "section": f"{doc.metadata['section']} (국제운전면허증 협약)",
            "korean_license": True,
            "fcdo_basis": True,
        },
    )


def license_documents(question: str, country_slugs: list[str]) -> list[Document]:
    """운전 질문이면 나라마다 표의 값을 참고 문서 하나로 만듭니다. 표에 없는 나라는 건너뜁니다."""
    if not DRIVING_WORDS.search(question):
        return []

    documents = []
    for slug in country_slugs:
        text = describe(slug, question)
        if text is None:
            rejected = rejected_document(slug)
            if rejected:
                documents.append(rejected)
            continue
        if slug in LOCAL_ONLY:
            url = LOCAL_ONLY[slug][1]
        else:
            url = IDP_URL if slug in IDP_OK else ENGLISH_URL
        documents.append(Document(
            page_content=text,
            metadata={
                "country": display_name(slug),
                "country_slug": slug,
                "section": SECTION,
                "source": url,
                "updated_at": CHECKED_AT,
                "korean_license": True,
            },
        ))
    return documents


def context_note(documents) -> str:
    """참고 문서에 면허 표가 들어 있으면 그 번호를 짚어 주는 지시문. 없으면 빈 글."""
    found = [
        (f"[문서 {i}]", doc.page_content)
        for i, doc in enumerate(documents, start=1) if doc.metadata.get("korean_license")
    ]
    if not found:
        return ""
    return CONTEXT_NOTE.format(
        numbers=", ".join(number for number, _ in found),
        verdicts=" ".join(text.splitlines()[0] for _, text in found),
        details="".join(order for words, order in DETAILS if any(words in text for _, text in found)),
    )
