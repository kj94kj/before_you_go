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
from services.travel.limits import usage_tracker
from services.travel.parse import load_all_documents, load_countries
from services.travel.store import get_embeddings, get_travel_store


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
    english_query: str = Field(
        description="영어 여행 권고 문서를 검색할 영어 키워드 문장"
    )
    question_type: Literal[
        "visa", "passport_lost", "incident", "crime", "general_safety", "specific_risk", "other"
    ] = Field(
        description="질문 유형. 지시문 5)의 일곱 가지 중 질문의 뜻에 가장 가까운 것 하나"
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
        if self.question_type == "crime":
            return SAFETY_QUERY
        # 넓은 안전 질문이라도 LLM이 구체적인 주제(trekking, diving …)를 짚었으면 그 검색어를 그대로 씁니다.
        # "네팔에서 혼자 트레킹해도 돼?"가 general_safety 로 분류되어 범죄 문단만 나왔고,
        # "범죄 말고 트레킹 자체는?"이라고 다시 물어도 같은 검색어로 바뀌어 "Trekking in Nepal" 문단을 못 찾았습니다.
        if self.question_type == "general_safety" and not self.has_activity_topic:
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
    def has_activity_topic(self) -> bool:
        """specific_topic 이 '안전', '치안'을 뜻하는 말이 아니라 활동이나 물건 같은 구체적인 주제인지."""
        topic = self.specific_topic.strip().lower()
        return bool(topic) and not GENERIC_SAFETY_TOPIC.search(topic)

    @property
    def extra_query(self) -> str | None:
        """넓은 안전 질문일 때 범죄 문단 뒤에 덧붙여 찾을 검색어 (건강, 자연재해). 그 밖에는 None."""
        return HEALTH_DISASTER_QUERY if self.question_type == "general_safety" else None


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
        "5) question_type은 아래 일곱 가지 중 질문의 뜻에 가장 가까운 것 하나를 고르세요. "
        "단어가 아니라 뜻으로 고릅니다.\n"
        "- visa: 추가 허가 없이 입국할 수 있는지, 얼마나 머물 수 있는지. 비자·무비자 체류 기간·전자여행허가는 "
        "여권 국적마다 달라 이 문서(영국 국민 기준)로 답하면 안 됩니다. '비자'라는 말이 없어도 해당합니다 "
        "('비자 필요해?', '여권만 있으면 됨?', '그냥 가도 돼?', '미리 신청하거나 받아야 할 거 있어?', '며칠까지 있을 수 있어?').\n"
        "- passport_lost: 여권을 잃어버렸거나 도난당해 지금 여권이 없는 상황 ('여권 잃어버리면 어디로 연락해?').\n"
        "- incident: 소지품 도난·강도, 체포·구금, 교통사고·응급 상황을 당했을 때 누구에게 연락하고 어떻게 대처하느냐 "
        "('지갑 도난당했어', '체포되면 어떻게 돼?', '사고 나면?').\n"
        "- crime: 치안. 사람이 해치는 위험이 그 나라에 많은지 "
        "('필리핀 치안', '소매치기 많아?', '밤에 혼자 다녀도 안전해?', '위험한 동네 있어?').\n"
        "- general_safety: 무엇이 위험한지 정하지 않고 그 나라가 안전한지 통째로 물을 때 "
        "('멕시코 안전해?', '지금 가도 괜찮아?').\n"
        "- specific_risk: 몸이나 환경의 특정 위험. 수돗물·음식·질병·벌레·지진·태풍·날씨·교통 "
        "('수돗물 마셔도 돼?', '길거리 음식 안전해?', '지진 위험해?', '모기 조심해야 해?').\n"
        "- other: 그 밖의 모든 질문. 법·규정·처벌·예절·약·세관 반입·운전 "
        "('음주운전 걸리면 어떻게 돼?', '입국할 때 담배 몇 갑까지 돼?', '여권 유효기간 얼마나 남아야 해?', "
        "'호텔에 여권 맡겨도 돼?', '여권 들고 다녀야 해?', '입국신고서 써야 해?').\n"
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
# 그래서 영어 검색어가 아니라 한국어 질문의 뜻으로 먼저 나눕니다 (SearchPlan.question_type).
SAFETY_QUERY = (
    "crime street crime robbery theft pickpocketing bag snatching scams violent crime "
    "protecting yourself and your belongings kidnapping terrorism"
)
# LLM이 "멕시코 안전해?"의 specific_topic 에 safety, crime 같은 말을 적을 때가 있습니다. 이런 말은 주제로 치지 않습니다.
GENERIC_SAFETY_TOPIC = re.compile(r"^(general |overall |public |personal |travel |tourist )*(safety|security|safe|crime|danger|risks?)$")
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

plan_llm = ChatOpenAI(model="gpt-4o-mini", temperature=0, callbacks=[usage_tracker])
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


def brief(documents: list[Document]) -> dict:
    """추적 기록에는 찾은 문단의 본문 대신 개수와 제목만 남깁니다. 검색 한 번에 20개씩이라 본문까지 보내면 큽니다."""
    return {
        "count": len(documents),
        "sections": [f"{doc.metadata.get('country_slug')} / {doc.metadata.get('section')}" for doc in documents],
    }


# 키워드 검색 색인은 나라마다 처음 한 번만 만듭니다. 추적을 캐시 안쪽에 걸어서, 실제로 만들 때만 기록이 남습니다.
@lru_cache(maxsize=256)
@traceable(name="travel_bm25_index", run_type="chain", process_outputs=lambda retriever: {"built": retriever is not None})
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


# 벡터 검색은 "질문을 벡터로 바꾸기(OpenAI 호출)"와 "문서 DB에서 찾기"로 나눠서 부릅니다.
# 예전에는 similarity_search 한 번이 둘을 함께 해서, 느릴 때 어느 쪽인지 알 수 없었습니다.
@traceable(name="travel_embed", run_type="embedding", process_outputs=lambda vector: {"dimensions": len(vector)})
def embed_query(query: str) -> list[float]:
    return get_embeddings().embed_query(query)


@traceable(
    name="travel_vector_search",
    run_type="retriever",
    process_inputs=lambda inputs: {key: value for key, value in inputs.items() if key != "embedding"},
    process_outputs=brief,
)
def search_by_vector(embedding: list[float], country_slug: str | None, k: int = 20) -> list[Document]:
    kwargs = {"k": k}
    if country_slug:
        kwargs["filter"] = {"country_slug": country_slug}
    return get_travel_store().similarity_search_by_vector(embedding, **kwargs)


def vector_search(query: str, country_slug: str | None, k: int = 20) -> list[Document]:
    return search_by_vector(embed_query(query), country_slug, k)


@traceable(name="travel_keyword_search", run_type="retriever", process_outputs=brief)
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


# 단계 검색에서 검색어 하나가 살펴보는 문단 수와, 그 가운데 받는 문단 수.
STAGE_CANDIDATES = 10
STAGE_KEEP = 3
# 검색어로 하나도 못 찾았을 때 문서 전체에서 단어로 찾아 받는 문단 수.
SCAN_KEEP = 5


def scan_documents(words: re.Pattern, country_slug: str, limit: int = SCAN_KEEP) -> list[Document]:
    """그 나라 문서 전체에서 주제 단어가 든 문단. 단어가 많이 나오는 문단부터."""
    counted = [
        (len(words.findall(doc.page_content)), doc)
        for doc in load_all_documents() if doc.metadata["country_slug"] == country_slug
    ]
    matched = sorted((item for item in counted if item[0]), key=lambda item: -item[0])
    return [doc for _, doc in matched[:limit]]


# 주제 단어가 한 구절에만 스치듯 나오는 문단을 거릅니다. 술 버튼에 운전 문단 전체(음주운전 한 문장)와
# 성폭행 문단("피해자가 술을 마신 경우")이 들어왔습니다. 소제목에 주제 단어가 있거나,
# 본문에서 주제 단어가 차지하는 비율이 TOPIC_DENSITY 이상인 문단만 받습니다.
# 기준값: 받아야 하는 인도 Goa(40단어에 1번), 태국 Images on social media(31단어에 1번)와
# 버려야 하는 일본 Road travel·아랍에미리트 Sexual assault(123단어에 1번), 싱가포르 Road travel(165단어에 1번) 사이.
TOPIC_DENSITY = 1 / 50


def on_topic(words: re.Pattern, doc: Document) -> bool:
    if words.search(doc.metadata.get("section", "")):
        return True
    body = doc.page_content.split("\n", 1)[-1]
    count = len(words.findall(body))
    return count > 0 and count / max(len(body.split()), 1) >= TOPIC_DENSITY


@traceable(name="travel_staged_retrieve", run_type="retriever")
def staged_retrieve(staged: dict, country_slugs: list[str], mode: str = "hybrid") -> tuple[list[Document], list[dict]]:
    """버튼 질문용 단계 검색 (guide.STAGED). 문단 목록과, 단계마다 무엇을 받았는지의 기록을 돌려줍니다.

    검색어 1·2·3을 모두 검색해서 주제 단어가 든 문단만 단계마다 STAGE_KEEP개까지 받습니다 (앞 단계가 우선, 중복 제거).
    세 검색에서 하나도 못 받은 나라만 문서 전체를 단어로 훑습니다.
    """
    words = staged["words"]
    documents = []
    stages = []
    seen = set()
    for slug in country_slugs:
        found = 0
        for number, query in enumerate(staged["queries"], start=1):
            candidates = retrieve(query, [slug], mode, STAGE_CANDIDATES)
            kept = [
                doc for doc in candidates
                if doc.metadata["chunk_id"] not in seen and on_topic(words, doc)
            ][:STAGE_KEEP]
            seen.update(doc.metadata["chunk_id"] for doc in kept)
            documents.extend(kept)
            found += len(kept)
            stages.append({"country": slug, "stage": number, "sections": [doc.metadata["section"] for doc in kept]})
        if not found:
            kept = scan_documents(words, slug)
            documents.extend(kept)
            stages.append({"country": slug, "stage": "scan", "sections": [doc.metadata["section"] for doc in kept]})
    return documents, stages
