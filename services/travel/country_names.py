"""질문 글자에 나라 이름이 실제로 들어 있는지 코드로 확인합니다.

LLM은 "엘도라도 왕국"을 엘살바도르로, "제노비아 공국"을 리비아로 바꿔 답한 적이 있습니다.
그래서 LLM에는 뜻 파악(어느 나라를 말하는가)만 맡기고,
그 나라의 이름이 사용자의 질문에 정말 있는지는 여기서 확인합니다.

반대 방향(글에서 나라를 코드로 찾아내기)은 하지 않습니다. '교통수단'의 수단, '인도로 걷다'의 인도,
'여권이란'의 이란처럼 나라 이름과 같은 글자가 너무 많기 때문입니다.

이름은 세 곳에서 모읍니다.
1. GOV.UK 영어 이름과 slug
2. 외교부 데이터의 한국어 나라 이름 (data/mofa/*.json)
3. 아래 ALIASES: 줄임말과 자주 묻는 도시

"싱가폴", "말레이지아"처럼 표기만 조금 다른 이름은 목록에 일일이 넣지 않습니다.
LLM이 질문에서 나라를 가리킨 단어(country_mentions)를 함께 돌려주면,
그 단어가 질문에 실제로 있고 위 이름 중 하나와 발음이 비슷할 때 통과시킵니다 (mentioned).
"""
from difflib import SequenceMatcher
from functools import lru_cache

from services.travel import mofa
from services.travel.parse import load_countries


# 한국어 정식 이름으로는 안 잡히는 줄임말·다른 표기·도시. 필요할 때 여기에 추가합니다.
ALIASES = {
    "usa": ["미국", "미쿡", "usa", "america", "뉴욕", "하와이", "로스앤젤레스", "라스베이거스", "샌프란시스코",
            "괌", "사이판", "북마리아나"],
    "united-arab-emirates": ["아랍에미리트", "uae", "두바이", "아부다비"],
    "japan": ["도쿄", "오사카", "교토", "후쿠오카", "오키나와", "삿포로"],
    "thailand": ["태국", "방콕", "푸켓", "푸껫", "치앙마이", "파타야"],
    "indonesia": ["인니", "발리", "자카르타"],
    "vietnam": ["다낭", "하노이", "호치민", "나트랑", "푸꾸옥"],
    "philippines": ["세부", "마닐라", "보라카이"],
    "china": ["베이징", "상하이"],
    "taiwan": ["대만", "타이완", "타이베이"],
    "hong-kong": ["홍콩"],
    "macao": ["마카오"],
    "malaysia": ["쿠알라룸푸르", "코타키나발루"],
    "australia": ["호주", "시드니", "멜버른"],
    "new-zealand": ["뉴질랜드", "오클랜드"],
    "mexico": ["칸쿤", "멕시코시티"],
    "peru": ["쿠스코", "마추픽추"],
    "brazil": ["리우"],
    "canada": ["밴쿠버", "토론토"],
    "france": ["파리", "니스"],
    "spain": ["스페인", "마요르카", "바르셀로나", "마드리드"],
    "italy": ["베네치아", "베니스", "로마", "밀라노", "피렌체"],
    "germany": ["독일", "베를린", "뮌헨"],
    "netherlands": ["네덜란드", "암스테르담"],
    "switzerland": ["스위스"],
    "czechia": ["체코", "프라하"],
    "greece": ["그리스", "아테네", "산토리니"],
    "turkey": ["터키", "튀르키예", "이스탄불"],
    "egypt": ["이집트", "카이로"],
    "morocco": ["마라케시"],
    "south-africa": ["남아공", "케이프타운"],
    "saudi-arabia": ["사우디"],
    "india": ["델리", "뭄바이"],
    "cambodia": ["앙코르와트", "씨엠립"],
    "maldives": ["몰디브"],
    "russia": ["러시아", "모스크바"],
    "south-korea": ["한국", "대한민국"],
    "nepal": ["네팔", "카트만두"],
    # 외교부 데이터에는 정식 이름만 있어서 흔히 쓰는 이름을 더한 나라
    "kyrgyzstan": ["키르기스스탄", "키르기스"],
    "venezuela": ["베네수엘라"],
    "dominica": ["도미니카"],
    "dominican-republic": ["도미니카"],
    "federated-states-of-micronesia": ["마이크로네시아"],
    "cyprus": ["키프로스"],
    "mauritania": ["모리타니"],
    "marshall-islands": ["마셜"],
    "solomon-islands": ["솔로몬"],
    "myanmar": ["버마"],
    "bosnia-and-herzegovina": ["보스니아"],
    "trinidad-and-tobago": ["트리니다드"],
    "antigua-and-barbuda": ["앤티가"],
    "democratic-republic-of-the-congo": ["콩고"],
    # 외교부 데이터에 없어서 한국어 이름을 직접 적은 나라·지역
    "north-korea": ["북한"],
    "monaco": ["모나코"],
    "gibraltar": ["지브롤터"],
    "bermuda": ["버뮤다"],
    "aruba": ["아루바"],
    "curacao": ["퀴라소"],
    "anguilla": ["앵귈라"],
    "montserrat": ["몬트세랫"],
    "cayman-islands": ["케이맨"],
    "british-virgin-islands": ["영국령 버진아일랜드", "버진아일랜드"],
    "turks-and-caicos-islands": ["터크스 케이커스", "터크스케이커스"],
    "falkland-islands": ["포클랜드"],
    "french-polynesia": ["프랑스령 폴리네시아", "타히티", "보라보라"],
    "french-guiana": ["프랑스령 기아나"],
    "new-caledonia": ["뉴칼레도니아"],
    "guadeloupe": ["과들루프"],
    "martinique": ["마르티니크"],
    "mayotte": ["마요트"],
    "reunion": ["레위니옹"],
    "sint-maarten": ["신트마르턴"],
    "st-martin-and-st-barthelemy": ["생마르탱", "생바르텔레미"],
    "st-pierre-and-miquelon": ["생피에르 미클롱"],
    "bonaire-sint-eustatius-saba": ["보네르"],
    "cook-islands-tokelau-and-niue": ["쿡 제도", "쿡제도", "니우에", "토켈라우"],
    "pitcairn-island": ["핏케언"],
    "wallis-and-futuna": ["왈리스 푸투나"],
    "western-sahara": ["서사하라"],
    "antarctica-british-antarctic-territory": ["남극"],
    "british-indian-ocean-territory": ["영국령 인도양"],
    "south-georgia-and-south-sandwich-islands": ["사우스조지아"],
    "st-helena-ascension-and-tristan-da-cunha": ["세인트헬레나"],
}


@lru_cache(maxsize=1)
def names_by_slug() -> dict[str, tuple[str, ...]]:
    """{slug: (소문자 이름, ...)}"""
    names = {
        slug: {title.removesuffix(" travel advice").lower(), slug.replace("-", " ")}
        for slug, title in load_countries().items()
    }

    slug_by_iso2 = {iso2: slug for slug, iso2 in mofa.SLUG_TO_ISO2.items()}
    for topic in mofa.DATASETS:
        for iso2, rows in mofa.load(topic)[1].items():
            slug = slug_by_iso2.get(iso2)
            if slug in names and rows[0].get("country_nm"):
                names[slug].add(rows[0]["country_nm"].strip().lower())

    for slug, aliases in ALIASES.items():
        if slug in names:
            names[slug].update(alias.lower() for alias in aliases)

    return {slug: tuple(sorted(values, key=len, reverse=True)) for slug, values in names.items()}


# 화면에 보여 줄 한국어 이름. 외교부 데이터의 정식 이름이 어색한 나라만 적습니다.
DISPLAY_NAMES = {
    "usa": "미국",
    "turkey": "튀르키예",
    "nepal": "네팔",
    "kyrgyzstan": "키르기스스탄",
    "venezuela": "베네수엘라",
    "south-korea": "한국",
}


@lru_cache(maxsize=1)
def display_names() -> dict[str, str]:
    """{slug: 화면에 보여 줄 한국어 이름}. 이 이름으로 다시 질문해도 named_in 을 통과합니다."""
    slug_by_iso2 = {iso2: slug for slug, iso2 in mofa.SLUG_TO_ISO2.items()}
    names = {}
    for topic in mofa.DATASETS:
        for iso2, rows in mofa.load(topic)[1].items():
            slug = slug_by_iso2.get(iso2)
            if slug and rows[0].get("country_nm"):
                names.setdefault(slug, rows[0]["country_nm"].strip())
    # 외교부 데이터에 없는 지역은 ALIASES 의 첫 이름을 씁니다.
    for slug, aliases in ALIASES.items():
        names.setdefault(slug, aliases[0])
    names.update(DISPLAY_NAMES)
    return names


def display_name(slug: str) -> str:
    title = load_countries().get(slug, slug)
    return display_names().get(slug) or title.removesuffix(" travel advice")


@lru_cache(maxsize=1)
def korean_names_ready() -> bool:
    """외교부 데이터를 아직 받지 않았으면 한국어 이름이 거의 없어서 확인을 건너뜁니다."""
    return any(mofa.load(topic)[1] for topic in mofa.DATASETS)


def named_in(text: str, slug: str) -> bool:
    """이 나라의 이름(또는 줄임말·도시)이 글에 들어 있는지."""
    if not korean_names_ready():
        return True
    text = text.lower()
    return any(name in text for name in names_by_slug().get(slug, ()))


# FCDO 문서가 따로 없고 다른 나라 문서에 포함되는 지역입니다.
# {LLM이 줄 수 있는 영어 이름: (문서 slug, 한국어 이름)}. 한국어 이름은 ALIASES 에도 넣어 둡니다.
TERRITORIES = {
    "guam": ("usa", "괌"),
    "northern mariana islands": ("usa", "북마리아나"),
    "saipan": ("usa", "사이판"),
    "hawaii": ("usa", "하와이"),
}
# 별도 문서가 없다는 안내를 붙일 지역. 하와이는 미국의 주라서 안내하지 않습니다.
TERRITORY_NOTICE = (
    "{name} 지역은 영국 FCDO 여행 권고에 따로 문서가 없어 {country} 문서를 기준으로 안내합니다. "
    "{name} 지역에만 적용되는 규정은 다를 수 있습니다."
)
NOTICE_TERRITORIES = {"괌": "usa", "사이판": "usa", "북마리아나": "usa"}


def territory_notices(question: str, country_slugs: list[str]) -> list[str]:
    return [
        TERRITORY_NOTICE.format(name=name, country=display_name(slug))
        for name, slug in NOTICE_TERRITORIES.items()
        if name in question and slug in country_slugs
    ]


# 한글 음절을 초성·중성·종성으로 풉니다. "싱가폴"과 "싱가포르"는 글자로는 절반만 같지만 자모로는 거의 같습니다.
CHOSEONG = "ㄱㄲㄴㄷㄸㄹㅁㅂㅃㅅㅆㅇㅈㅉㅊㅋㅌㅍㅎ"
JUNGSEONG = "ㅏㅐㅑㅒㅓㅔㅕㅖㅗㅘㅙㅚㅛㅜㅝㅞㅟㅠㅡㅢㅣ"
JONGSEONG = " ㄱㄲㄳㄴㄵㄶㄷㄹㄺㄻㄼㄽㄾㄿㅀㅁㅂㅄㅅㅆㅇㅈㅊㅋㅌㅍㅎ"
# 이 값보다 비슷해야 같은 나라의 다른 표기로 봅니다.
# 싱가폴~싱가포르 0.94, 말레이지아~말레이시아 0.91, 벹남~베트남 0.92 는 통과하고,
# 엘도라도~엘살바도르 0.57, 제노비아~조지아 0.71, 나니아~탄자니아 0.80 은 통과하지 못합니다.
SIMILAR = 0.85


def jamo(text: str) -> str:
    letters = []
    for char in text.lower():
        code = ord(char) - 0xAC00
        if 0 <= code < 11172:
            letters.append(CHOSEONG[code // 588])
            letters.append(JUNGSEONG[code % 588 // 28])
            if code % 28:
                letters.append(JONGSEONG[code % 28])
        elif not char.isspace():
            letters.append(char)
    return "".join(letters)


def similar_name(mention: str, slug: str) -> bool:
    """이 단어가 이 나라 이름의 다른 표기로 볼 만큼 비슷한지."""
    spelled = jamo(mention)
    if len(spelled) < 4:
        return False
    return any(
        SequenceMatcher(None, spelled, jamo(name), autojunk=False).ratio() >= SIMILAR
        for name in names_by_slug().get(slug, ())
    )


def mentioned(text: str, slug: str, mentions: list[str] = ()) -> bool:
    """이 나라가 글에 적혀 있는지. 정확한 이름이 없으면 LLM이 짚은 단어가 글에 있고 이름과 비슷한지 봅니다."""
    if named_in(text, slug):
        return True
    lowered = text.lower()
    return any(
        mention.strip() and mention.strip().lower() in lowered and similar_name(mention.strip(), slug)
        for mention in mentions
    )
