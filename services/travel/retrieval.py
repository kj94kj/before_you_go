"""질문 이해(국가 추출 + 영어 검색어) → 국가 필터 하이브리드 검색.

문서는 영어, 질문은 한국어라서 두 가지 문제가 생깁니다.
1. BM25는 "운전"으로 "driving"을 못 찾습니다.
2. "일본"이 어느 문서인지 알아야 다른 나라 문서가 섞이지 않습니다.
그래서 LLM 호출 한 번으로 (국가, 영어 검색어)를 뽑고,
국가가 잡히면 그 나라 문서 안에서만 검색합니다.
"""
import re
from itertools import zip_longest
from typing import Literal
from functools import lru_cache

from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from langsmith import traceable
from pydantic import BaseModel, Field, field_validator

from services.travel.country_names import TERRITORIES
from services.travel.parse import load_all_documents, load_countries
from services.travel.store import get_travel_store


class SearchPlan(BaseModel):
    countries: list[str] = Field(
        description="질문이 가리키는 나라의 영어 이름(GOV.UK 표기). 특정 나라가 없으면 빈 목록"
    )
    country_mentions: list[str] = Field(
        description=(
            "countries에 적은 나라를 사용자가 질문(또는 이전 대화)에서 가리킨 단어를 글자 그대로. "
            "조사는 빼고 이름만 적습니다 (예: '싱가폴에서 껌 씹어도 돼?' → ['싱가폴']). "
            "특정 나라가 없으면 빈 목록"
        )
    )
    specific_topic: str = Field(
        description=(
            "질문이 묻는 구체적인 행동·물건·주제를 영어 한두 단어로 "
            "(예: alcohol, vaping, kissing, dress code, driving, trekking, crime, medicine, visa). "
            "예절·매너·문화·금기·하면 안 되는 행동·특이한 점처럼 나라 전반을 물어서 "
            "구체적인 주제가 없으면 빈 문자열"
        )
    )
    culture_overview: bool = Field(
        description=(
            "specific_topic이 비어 있고, 그 나라의 예절·매너·문화·관습·금기·하면 안 되는 행동·"
            "특이한 점을 통째로 물을 때만 true (예: '일본 예절 주의할 게 있어?', "
            "'태국에서 금기시되는 행동은?', '한국과 비교해서 일본의 특이한 점?'). 그 밖에는 false"
        )
    )
    safety_kind: Literal["none", "crime", "general", "specific"] = Field(
        description=(
            "질문이 걱정하는 위험의 종류. 단어가 아니라 뜻으로 고릅니다. "
            "crime(치안): 사람이 해치는 위험을 나라 전반으로 물을 때 — 치안, 범죄, 소매치기·강도·납치·사기가 "
            "많은지, 밤에 혼자 다녀도 되는지 (예: '필리핀 치안', '밤에 다녀도 안전해?', '소매치기 많아?'). "
            "general(넓은 안전): 무엇이 위험한지 정하지 않고 그 나라가 안전한지·위험한지 통째로 물을 때 "
            "(예: '멕시코 안전해?', '이집트 위험해?', '지금 가도 괜찮아?'). "
            "specific(대상 있는 안전): 몸이나 환경의 특정 위험을 물을 때 — 수돗물, 음식, 질병, 예방접종, "
            "지진·태풍·날씨, 교통, 수영 등 (예: '수돗물 마셔도 돼?', '지진 위험해?', '모기 조심해야 해?'). "
            "none: 위험이나 안전을 묻는 질문이 아닐 때 (법, 규정, 예절, 비자, 약 반입 등)"
        )
    )
    english_query: str = Field(
        description="영어 여행 권고 문서를 검색할 영어 키워드 문장"
    )
    nationality_dependent: bool = Field(
        description=(
            "질문이 다음 넷 중 하나를 직접 물을 때만 true: 비자가 필요한지, "
            "무비자로 며칠 머물 수 있는지, ESTA·eTA 같은 전자여행허가가 필요한지, "
            "자기 나라 대사관·영사관 연락처. 그 밖에는 false "
            "(운전면허, 입국 신고서·서류, 세관, 현금 한도, 출국세, 현지 법, 안전, 건강, "
            "현지 긴급 전화번호 등)"
        )
    )
    consular_help: Literal["none", "passport", "incident"] = Field(
        description=(
            "자기 나라 공관(대사관·영사관)의 도움이 필요한 상황인지. "
            "passport: 여권을 잃어버렸거나 도난·훼손되어 재발급이 필요한 상황. "
            "incident: 소지품 도난·강도, 체포·구금, 교통사고·큰 사고나 응급 상황처럼 "
            "현지 대응(경찰 신고 등)과 공관 도움이 함께 필요한 상황. "
            "none: 그 밖의 모든 질문 (여권 유효기간, 범죄가 많은지 같은 일반 치안, 규정을 묻는 질문 포함)"
        )
    )

    @field_validator("specific_topic")
    @classmethod
    def empty_topic(cls, value: str) -> str:
        """LLM이 '주제 없음'을 빈 문자열 대신 none 이라고 적을 때가 있어서 빈 문자열로 맞춥니다."""
        return "" if value.strip().lower() in ("none", "n/a", "없음") else value

    @property
    def query(self) -> str:
        """실제 검색에 쓰는 검색어. 예절·문화 질문은 문서의 소제목 표현에 맞춥니다."""
        if self.culture_overview and not self.specific_topic.strip():
            return CULTURE_QUERY
        # 치안과 넓은 안전 질문은 범죄 소제목을 먼저 찾습니다. 대상이 있는 안전 질문은 그 주제 그대로 찾습니다.
        if self.safety_kind in ("crime", "general"):
            return SAFETY_QUERY
        if OFF_VOCABULARY.search(self.english_query):
            # LLM 판정이 빗나가도 검색어에 문서에 없는 말이 남아 있으면 문서 표현으로 바꿉니다.
            # 이때 customs 는 "관습"이라는 뜻으로 쓴 것이라 함께 뺍니다 (문서에서는 세관).
            rest = re.sub(r"\bcustoms\b", " ", OFF_VOCABULARY.sub(" ", self.english_query), flags=re.IGNORECASE)
            return " ".join(rest.split() + [CULTURE_QUERY])
        if PHOTO_WORDS.search(self.english_query):
            return f"{self.english_query} {PHOTO_QUERY}"
        return self.english_query

    @property
    def extra_query(self) -> str | None:
        """넓은 안전 질문일 때 범죄 문단 뒤에 덧붙여 찾을 검색어 (건강, 자연재해). 그 밖에는 None."""
        return HEALTH_DISASTER_QUERY if self.safety_kind == "general" else None


plan_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "사용자는 영국 FCDO 해외여행 권고 문서에 대해 질문합니다.\n"
        "1) 질문이 가리키는 나라를 GOV.UK 표기 영어 이름으로 적으세요 "
        "(예: 일본→Japan, 아랍에미리트/두바이→United Arab Emirates, 미국→USA, 한국→South Korea). "
        "도시만 나오면 그 도시가 속한 나라를 적으세요. 특정 나라가 없으면 빈 목록입니다. "
        "싱가폴·말레이지아처럼 표기가 조금 달라도 같은 나라로 보고, "
        "괌·사이판·하와이는 USA로 적으세요. "
        "country_mentions에는 사용자가 그 나라를 가리킨 단어를 글자 그대로 적으세요.\n"
        "2) 영어 문서 검색용 영어 검색어를 쓰세요. 문서에 나올 법한 표현을 넣으세요 "
        "(예: 운전 → driving road travel driving licence international driving permit, "
        "전자담배 → vapes e-cigarettes ban, 껌 → chewing gum).\n"
        "3) 예절·매너·문화·금기·하면 안 되는 행동·특이한 점을 전반적으로 묻는 질문이면 "
        "culture_overview를 true로 하세요. 이 문서에서 customs는 세관(Customs rules)을 뜻하니 "
        "세관을 묻는 질문에만 쓰세요.\n"
        "4) '한국과 비교해서 일본은?'처럼 한국이 비교 기준으로만 나오면 "
        "묻는 대상인 나라만 적고, 검색어에도 비교 표현(compared to, differences from)을 넣지 마세요.\n"
        "6) safety_kind는 질문이 걱정하는 위험의 뜻으로 고르세요. 한국어 '치안'은 범죄를, '안전'은 건강·재해까지 "
        "포함하지만 영어로는 둘 다 safety가 되므로 영어로 옮기기 전에 한국어 뜻으로 판단하세요. "
        "사람이 해치는 위험(치안, 범죄, 소매치기, '밤에 다녀도 안전해?')은 crime, "
        "대상 없이 나라가 안전한지 통째로 물으면 general, "
        "수돗물·음식·질병·지진·날씨·교통처럼 특정 위험이면 specific, 그 밖에는 none입니다.\n"
        "5) 여권 분실·도난·재발급이면 consular_help를 passport로, 도난·체포·사고를 당했을 때 "
        "어떻게 하느냐는 질문이면 incident로, 그 밖에는 none으로 하세요.\n"
        "이전 대화는 생략된 나라·주제를 채우는 데만 쓰세요."
    ),
    ("human", "이전 대화:\n{history}\n\n현재 질문:\n{question}"),
])

# "예절", "매너", "금기"를 그대로 옮긴 etiquette, manners, taboo 는 FCDO 문서에 없고,
# customs 는 세관(Customs rules) 청크를 끌어옵니다. 그래서 폭넓은 문화 질문은
# LLM이 뜻만 판정하고(culture_overview), 검색어는 문서의 소제목 표현으로 고정합니다.
# LLM이 "술 마셔도 돼?" 같은 질문까지 문화 질문으로 볼 때가 있어서,
# 구체적인 주제(specific_topic)를 먼저 적게 하고 그것이 비어 있을 때만 바꿉니다.
# FCDO 문서(226개국, 약 1.2만 청크)에 etiquette, manners 는 한 번도 나오지 않고 taboo 는 3번뿐입니다.
OFF_VOCABULARY = re.compile(r"\b(etiquette|manners?|taboos?)\b", re.IGNORECASE)
CULTURE_QUERY = (
    "laws and cultural differences public behaviour illegal offence "
    "dress respect local traditions"
)

# "치안", "안전해?"는 safety, security 로 옮겨지는데, 안전 관련 문단은 모두 맨 앞에
# "Safety and security"라는 제목이 붙어 있어서 이 말로는 문단을 가려낼 수 없습니다.
# 필리핀 치안을 물었을 때 강도·납치 문단 대신 "출발 전 안내", "시위", "날씨" 문단이 올라왔습니다.
# 한국어의 "치안"은 범죄를 뜻하므로 범죄 소제목을 가장 먼저, 그다음 테러·납치 소제목 표현으로 찾습니다.
# 한국어 "치안"(범죄)과 "안전"(건강·재해 포함)은 영어로 둘 다 safety 가 되어 구분이 사라집니다.
# 그래서 영어 검색어가 아니라 한국어 질문의 뜻으로 먼저 나눕니다 (SearchPlan.safety_kind).
SAFETY_QUERY = (
    "crime street crime robbery theft pickpocketing bag snatching scams violent crime "
    "protecting yourself and your belongings kidnapping terrorism"
)
# 넓은 안전 질문("멕시코 안전해?")은 범죄 문단을 먼저 찾고, 이 검색어로 건강·자연재해 문단을 덧붙입니다.
HEALTH_DISASTER_QUERY = (
    "vaccine recommendations and health risks healthcare medical treatment "
    "extreme weather and natural disasters earthquakes flooding"
)
# 넓은 안전 질문에서 덧붙이는 문단 수. 나머지 자리는 범죄 문단이 씁니다.
EXTRA_DOCUMENTS = 2

# "사진 촬영 규정"은 photography regulations 로 옮겨지는데, FCDO 문서의 소제목은
# "Taking photos in secure areas", "Using cameras and binoculars in secure areas"처럼 다르게 쓰여 있어
# 아랍에미리트·라오스의 촬영 금지 청크를 놓쳤습니다. 문서 표현을 검색어 뒤에 붙입니다.
PHOTO_WORDS = re.compile(r"\bphoto(s|graph\w*)?\b|\bfilming\b|\bcameras?\b", re.IGNORECASE)
PHOTO_QUERY = "taking photos photographing cameras secure areas military sites government buildings airports"

plan_llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
plan_chain = plan_prompt | plan_llm.with_structured_output(SearchPlan, method="json_schema")


def normalize(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", name.lower())


def resolve_country_slugs(names: list[str]) -> list[str]:
    """LLM이 준 영어 이름을 실제 GOV.UK slug로 맞춥니다. 못 맞추면 버립니다."""
    countries = load_countries()
    by_name = {normalize(title): slug for slug, title in countries.items()}
    by_slug = {normalize(slug): slug for slug in countries}
    # 괌처럼 문서가 따로 없는 지역은 그 지역이 포함된 나라 문서로 연결합니다.
    by_territory = {normalize(name): slug for name, (slug, _) in TERRITORIES.items()}

    slugs = []
    for name in names:
        key = normalize(name)
        slug = by_name.get(key) or by_slug.get(key) or by_territory.get(key)
        if slug and slug not in slugs:
            slugs.append(slug)
    return slugs


@traceable(name="travel_plan", run_type="chain")
async def make_plan(question: str, history_text: str = "없음") -> SearchPlan:
    return await plan_chain.ainvoke({"history": history_text, "question": question})


def tokenize(text: str) -> list[str]:
    """BM25용 토큰화. 소문자로 바꾸고 구두점을 떼고 복수형 s를 지웁니다.

    기본값(공백 분리)은 'vapes'와 'vape,'를 다른 단어로 봐서 검색이 빗나갑니다.
    """
    words = re.findall(r"[a-z0-9]+", text.lower())
    return [w[:-1] if len(w) > 3 and w.endswith("s") else w for w in words]


@lru_cache(maxsize=256)
def get_bm25(country_slug: str | None) -> BM25Retriever | None:
    documents = [
        doc for doc in load_all_documents()
        if country_slug is None or doc.metadata["country_slug"] == country_slug
    ]
    if not documents:
        return None
    retriever = BM25Retriever.from_documents(documents, preprocess_func=tokenize)
    retriever.k = 20
    return retriever


def vector_search(query: str, country_slug: str | None, k: int = 20) -> list[Document]:
    kwargs = {"k": k}
    if country_slug:
        kwargs["filter"] = {"country_slug": country_slug}
    return get_travel_store().similarity_search(query, **kwargs)


def keyword_search(query: str, country_slug: str | None) -> list[Document]:
    retriever = get_bm25(country_slug)
    return retriever.invoke(query) if retriever else []


def rrf(result_lists: list[list[Document]], c: int = 60) -> list[Document]:
    """Reciprocal Rank Fusion. chunk_id 기준으로 순위를 합칩니다."""
    scores: dict[str, float] = {}
    documents: dict[str, Document] = {}

    for results in result_lists:
        for rank, doc in enumerate(results, start=1):
            key = doc.metadata["chunk_id"]
            scores[key] = scores.get(key, 0.0) + 1 / (c + rank)
            documents.setdefault(key, doc)

    ranked = sorted(scores, key=scores.get, reverse=True)
    return [documents[key] for key in ranked]


@traceable(name="travel_retrieve", run_type="retriever")
def retrieve(
    query: str,
    country_slugs: list[str],
    mode: str = "hybrid",
    top_k: int = 5,
) -> list[Document]:
    # 나라가 여러 개면(예: 일본과 싱가포르 비교) 나라별로 검색해서 번갈아 섞습니다.
    targets: list[str | None] = country_slugs or [None]

    per_country = []
    for slug in targets:
        if mode == "vector":
            results = vector_search(query, slug)
        elif mode == "keyword":
            results = keyword_search(query, slug)
        elif mode == "hybrid":
            results = rrf([vector_search(query, slug), keyword_search(query, slug)])
        else:
            raise ValueError("지원하지 않는 검색 방식입니다.")
        per_country.append(results)

    if len(per_country) == 1:
        return per_country[0][:top_k]

    merged = []
    for row in zip_longest(*per_country):
        merged.extend(doc for doc in row if doc is not None)
    return merged[:top_k]
