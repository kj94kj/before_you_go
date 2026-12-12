import asyncio
import re

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from langsmith import traceable

from schemas.rag import RagAnswer, RagTurn
from services.travel import mofa
from services.travel.country_names import named_in
from services.travel.retrieval import make_plan, resolve_country_slugs, retrieve


LICENSE_NOTICE = (
    "출처: 영국 외교부(FCDO) 해외여행 권고, GOV.UK. "
    "Contains public sector information licensed under the Open Government Licence v3.0."
)

NO_ANSWER = "제공된 여행 권고 문서에서 답변을 확인할 수 없습니다."
UNKNOWN_COUNTRY = "여행 권고 문서에서 찾을 수 없는 나라입니다: {names}"
COUNTRY_UNVERIFIED = (
    "어느 나라 이야기인지 확인하지 못했습니다. "
    "실제 나라 이름을 함께 적어 주세요 (예: '태국 치앙마이에서 전자담배 피워도 돼?')."
)
COUNTRY_ASK = "어느 나라 이야기인지 알려 주세요 (예: '일본에서 전자담배 피워도 돼?')."
COUNTRY_NEEDED = (
    "비자·대사관·여행경보 정보는 나라마다 다릅니다. 어느 나라인지 함께 물어봐 주세요. "
    "외교부 해외안전여행(https://www.0404.go.kr)에서도 확인할 수 있습니다."
)

# 한국 국민 기준으로 답해야 하는 주제는 FCDO 문서 대신 외교부 데이터(mofa.py)로 답합니다.
# LLM 판정이 "무비자로 며칠?" 같은 표현을 놓칠 때가 있어서 단어로 한 번 더 확인합니다.
TOPIC_WORDS = {
    "entry_visa": re.compile(r"비자(?!\s*카드)|사증|(?<![a-z])(esta|eta)(?![a-z])|전자여행허가", re.IGNORECASE),
    "embassy": re.compile(r"대사관|영사관|공관"),
    "travel_alarm": re.compile(r"여행\s*경보|경보\s*단계|여행\s*금지(?!\s*(품목|물품|물건))|여행\s*자제|출국\s*권고"),
}


def mofa_topics(question: str, nationality_dependent: bool) -> list[str]:
    topics = [topic for topic, words in TOPIC_WORDS.items() if words.search(question)]
    # 단어는 없지만 LLM이 국적 의존으로 본 질문(예: 후속 질문 "거기는 며칠 있을 수 있어?")은 입국 요건으로 봅니다.
    if not topics and nationality_dependent:
        topics = ["entry_visa"]
    return topics

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

answer_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "당신은 해외여행자가 현지 법과 주의사항을 미리 알 수 있게 돕는 AI입니다.\n"
        "오직 아래 참고 문서(영국 FCDO 해외여행 권고, 영어)만 사실의 근거로 사용하고, 한국어로 답하세요.\n"
        "- 벌금 액수, 금지 품목, 처벌 수준처럼 구체적인 내용은 문서에 있는 그대로 옮기세요. 추측하지 마세요.\n"
        "- 문서에 불법이거나 처벌이 크다고 적힌 행동은 강조하되, 문서의 표현 수준을 바꾸지 마세요 "
        "('허가가 필요하다', '규제된다'를 '불법'이라고 쓰지 않기).\n"
        "- 문서에 없는 조언, 결론, 일반 상식을 덧붙이지 마세요.\n"
        "- 사용자는 한국인입니다. 문서의 'UK driving licence'처럼 영국에 한정된 표현은 "
        "'자국 운전면허증'처럼 풀어 쓰고, 영국 안에서만 해당하는 절차는 옮기지 마세요.\n"
        "- 비자·입국 요건과 운전면허 요건은 영국 국민 기준으로 쓰인 내용이므로, "
        "그 부분을 답할 때는 '영국 국민 기준'이라고 밝히고 한국 국민은 다를 수 있다고 알려 주세요.\n"
        "- 참고 문서에 근거가 없으면 확인할 수 없다고 답하고 answerable을 false로 하세요.\n"
        "- 인용 번호는 참고 문서의 [문서 N] 번호를 사용하세요.\n\n"
        "이전 대화:\n{history}\n\n"
        "참고 문서:\n{context}"
    ),
    ("human", "{question}"),
])

structured_chain = answer_prompt | llm.with_structured_output(RagAnswer, method="json_schema")
text_chain = answer_prompt | llm | StrOutputParser()


def format_history(history: list[RagTurn]) -> str:
    if not history:
        return "없음"
    return "\n".join(
        f"사용자: {turn.question}\nAI: {turn.answer}" for turn in history[-6:]
    )


def format_documents(documents) -> str:
    return "\n\n".join(
        f"[문서 {i}] {doc.metadata['country']} / {doc.metadata['section']} "
        f"(업데이트: {doc.metadata.get('updated_at', '')[:10]})\n{doc.page_content}"
        for i, doc in enumerate(documents, start=1)
    )


def make_sources(documents):
    return [
        {
            "number": i,
            "country": doc.metadata["country"],
            "section": doc.metadata["section"],
            "url": doc.metadata["source"],
            "updated_at": doc.metadata.get("updated_at"),
            "content": doc.page_content,
        }
        for i, doc in enumerate(documents, start=1)
    ]


@traceable(name="travel_prepare", run_type="chain")
async def prepare(question, history, country, mode, top_k):
    history_text = format_history(history)
    plan = await make_plan(question, history_text)

    unmatched = []
    unverified = []
    inherited = False
    if country:
        country_slugs = [country]
    else:
        llm_slugs = resolve_country_slugs(plan.countries)
        # LLM은 나라를 짚었는데 GOV.UK 목록에서 못 찾은 경우를 드러냅니다.
        unmatched = [name for name in plan.countries if not resolve_country_slugs([name])]

        # LLM이 고른 나라는 그대로 믿지 않습니다. 그 이름이 지금 질문이나 이전 질문에
        # 실제로 적혀 있을 때만 씁니다 ("엘도라도" → 엘살바도르 같은 바꿔치기 방지).
        # "그럼 전자담배는?"처럼 나라가 생략된 질문은 이전 질문에 적힌 나라를 이어받게 됩니다.
        asked = [question] + [turn.question for turn in history[-6:]]
        country_slugs = [
            slug for slug in llm_slugs
            if any(named_in(text, slug) for text in asked)
        ]
        unverified = [slug for slug in llm_slugs if slug not in country_slugs]
        inherited = any(not named_in(question, slug) for slug in country_slugs)

    # LLM에게 묻기 전에, 외교부 데이터로 답할 질문과 보류할 질문을 먼저 가려냅니다.
    topics = mofa_topics(question, plan.nationality_dependent)

    refusal = None
    direct = None
    if unmatched and not country_slugs:
        # 나라 필터 없이 전체를 검색하면 이름이 비슷한 다른 나라 문서로 답하게 됩니다.
        refusal = UNKNOWN_COUNTRY.format(names=", ".join(unmatched))
    elif unverified and not country_slugs:
        refusal = COUNTRY_UNVERIFIED
    elif not country_slugs:
        # 나라를 모르면 전체에서 검색하지 않고 되묻습니다.
        refusal = COUNTRY_NEEDED if topics else COUNTRY_ASK
    elif topics:
        direct = mofa.answer(topics, country_slugs, question)

    documents = [] if refusal or direct else await asyncio.to_thread(
        retrieve, plan.english_query, country_slugs, mode, top_k
    )

    search_info = {
        "countries": country_slugs,
        "english_query": plan.english_query,
        "unmatched_countries": unmatched,
        "unverified_countries": unverified,
        "inherited_country": inherited,
        "nationality_dependent": bool(topics),
        "source": "mofa" if direct else "fcdo",
        "mofa_topics": topics,
    }
    return documents, history_text, search_info, refusal or NO_ANSWER, direct


@traceable(name="travel_chat", run_type="chain")
async def ask(question, history, country=None, mode="hybrid", top_k=5):
    documents, history_text, search_info, no_answer, direct = await prepare(
        question, history, country, mode, top_k
    )

    if direct:
        return {**direct, "search": search_info, "license": mofa.LICENSE_NOTICE}

    if not documents:
        return {
            "answer": no_answer,
            "answerable": False,
            "citations": [],
            "sources": [],
            "search": search_info,
            "license": LICENSE_NOTICE,
        }

    result: RagAnswer = await structured_chain.ainvoke({
        "history": history_text,
        "context": format_documents(documents),
        "question": question,
    })

    citations = [n for n in result.citations if 1 <= n <= len(documents)]

    return {
        "answer": result.answer,
        "answerable": result.answerable,
        "citations": citations if result.answerable else [],
        "sources": make_sources(documents),
        "search": search_info,
        "license": LICENSE_NOTICE,
    }


async def stream(question, history, country=None, mode="hybrid", top_k=5):
    documents, history_text, search_info, no_answer, direct = await prepare(
        question, history, country, mode, top_k
    )

    yield {"event": "search", "data": search_info}

    if direct:
        # 외교부 답변은 LLM을 거치지 않으므로 한 번에 보냅니다.
        yield {"event": "sources", "data": direct["sources"]}
        yield {"event": "delta", "data": {"content": direct["answer"]}}
        yield {"event": "license", "data": {"text": mofa.LICENSE_NOTICE}}
        return

    yield {"event": "sources", "data": make_sources(documents)}

    if not documents:
        yield {
            "event": "delta",
            "data": {"content": no_answer},
        }
        return

    async for chunk in text_chain.astream({
        "history": history_text,
        "context": format_documents(documents),
        "question": question,
    }):
        yield {"event": "delta", "data": {"content": chunk}}

    yield {"event": "license", "data": {"text": LICENSE_NOTICE}}
