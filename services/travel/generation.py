import asyncio
import re

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from langsmith import traceable

from schemas.rag import RagAnswer, RagTurn
from services.travel.retrieval import make_plan, resolve_country_slugs, retrieve


LICENSE_NOTICE = (
    "출처: 영국 외교부(FCDO) 해외여행 권고, GOV.UK. "
    "Contains public sector information licensed under the Open Government Licence v3.0."
)

NO_ANSWER = "제공된 여행 권고 문서에서 답변을 확인할 수 없습니다."
UNKNOWN_COUNTRY = "여행 권고 문서에서 찾을 수 없는 나라입니다: {names}"
NATIONALITY_DEPENDENT = (
    "비자·입국 허가·대사관 정보는 국적마다 다릅니다. "
    "이 서비스의 문서는 영국 국민 기준이라 한국 국민에게 맞는 답을 드릴 수 없습니다. "
    "외교부 해외안전여행(https://www.0404.go.kr)에서 확인해 주세요."
)

# LLM 판정이 "무비자로 며칠?" 같은 표현을 놓칠 때가 있어서 단어로 한 번 더 확인합니다.
NATIONALITY_WORDS = re.compile(r"비자|대사관|영사관|(?<![a-z])(esta|eta)(?![a-z])", re.IGNORECASE)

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

    if country:
        country_slugs = [country]
    else:
        country_slugs = resolve_country_slugs(plan.countries)

    # LLM은 나라를 짚었는데 GOV.UK 목록에서 못 찾은 경우를 드러냅니다.
    unmatched = [] if country else [
        name for name in plan.countries
        if not resolve_country_slugs([name])
    ]

    # LLM에게 묻기 전에 보류할 질문을 먼저 걸러냅니다.
    nationality_dependent = plan.nationality_dependent or bool(NATIONALITY_WORDS.search(question))

    refusal = None
    if nationality_dependent:
        refusal = NATIONALITY_DEPENDENT
    elif unmatched and not country_slugs:
        # 나라 필터 없이 전체를 검색하면 이름이 비슷한 다른 나라 문서로 답하게 됩니다.
        refusal = UNKNOWN_COUNTRY.format(names=", ".join(unmatched))

    documents = [] if refusal else await asyncio.to_thread(
        retrieve, plan.english_query, country_slugs, mode, top_k
    )

    search_info = {
        "countries": country_slugs,
        "english_query": plan.english_query,
        "unmatched_countries": unmatched,
        "nationality_dependent": nationality_dependent,
    }
    return documents, history_text, search_info, refusal or NO_ANSWER


@traceable(name="travel_chat", run_type="chain")
async def ask(question, history, country=None, mode="hybrid", top_k=5):
    documents, history_text, search_info, no_answer = await prepare(
        question, history, country, mode, top_k
    )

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
    documents, history_text, search_info, no_answer = await prepare(
        question, history, country, mode, top_k
    )

    yield {"event": "search", "data": search_info}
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
