"""질문 이해(국가 추출 + 영어 검색어) → 국가 필터 하이브리드 검색.

문서는 영어, 질문은 한국어라서 두 가지 문제가 생깁니다.
1. BM25는 "운전"으로 "driving"을 못 찾습니다.
2. "일본"이 어느 문서인지 알아야 다른 나라 문서가 섞이지 않습니다.
그래서 LLM 호출 한 번으로 (국가, 영어 검색어)를 뽑고,
국가가 잡히면 그 나라 문서 안에서만 검색합니다.
"""
import re
from itertools import zip_longest
from functools import lru_cache

from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from langsmith import traceable
from pydantic import BaseModel, Field

from services.travel.parse import load_all_documents, load_countries
from services.travel.store import get_travel_store


class SearchPlan(BaseModel):
    countries: list[str] = Field(
        description="질문이 가리키는 나라의 영어 이름(GOV.UK 표기). 특정 나라가 없으면 빈 목록"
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


plan_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "사용자는 영국 FCDO 해외여행 권고 문서에 대해 질문합니다.\n"
        "1) 질문이 가리키는 나라를 GOV.UK 표기 영어 이름으로 적으세요 "
        "(예: 일본→Japan, 아랍에미리트/두바이→United Arab Emirates, 미국→USA, 한국→South Korea). "
        "도시만 나오면 그 도시가 속한 나라를 적으세요. 특정 나라가 없으면 빈 목록입니다.\n"
        "2) 영어 문서 검색용 영어 검색어를 쓰세요. 문서에 나올 법한 표현을 넣으세요 "
        "(예: 운전 → driving road travel driving licence international driving permit, "
        "전자담배 → vapes e-cigarettes ban, 껌 → chewing gum).\n"
        "이전 대화는 생략된 나라·주제를 채우는 데만 쓰세요."
    ),
    ("human", "이전 대화:\n{history}\n\n현재 질문:\n{question}"),
])

plan_llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
plan_chain = plan_prompt | plan_llm.with_structured_output(SearchPlan, method="json_schema")


def normalize(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", name.lower())


def resolve_country_slugs(names: list[str]) -> list[str]:
    """LLM이 준 영어 이름을 실제 GOV.UK slug로 맞춥니다. 못 맞추면 버립니다."""
    countries = load_countries()
    by_name = {normalize(title): slug for slug, title in countries.items()}
    by_slug = {normalize(slug): slug for slug in countries}

    slugs = []
    for name in names:
        key = normalize(name)
        slug = by_name.get(key) or by_slug.get(key)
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
