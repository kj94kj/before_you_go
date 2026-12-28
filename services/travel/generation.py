import asyncio
import logging
import re
import time
from contextvars import ContextVar

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from langsmith import get_current_run_tree, traceable

from schemas.rag import RagTurn
from services.travel import driving_license, mofa, translation
from services.travel.country_names import display_name, mentioned, territory_notices
from services.travel.guide import MISSING_NOTE, TOPIC_ABSENT, missing_topics, notices_for, staged_topic
from services.travel.ingredients import ingredient_notes
from services.travel.limits import usage_tracker
from services.travel.retrieval import EXTRA_DOCUMENTS, make_plan, resolve_country_slugs, retrieve, staged_retrieve


LICENSE_NOTICE = (
    "출처: 영국 외교부(FCDO) 해외여행 권고, GOV.UK. "
    "Contains public sector information licensed under the Open Government Licence v3.0."
)

NO_ANSWER = "제공된 여행 권고 문서에서 답변을 확인할 수 없습니다."
NOT_FOUND = "참고한 공식 여행 안내에는 이 주제에 대해 따로 적힌 주의사항이 없어요."
LIKELY_FINE = "특별히 문제 되는 규정은 없을 가능성이 높아요."
# 문서가 다루지 않을 뿐 실제로는 엄격한 주제(음주운전 등)에 틀린 안심을 주지 않도록 덧붙입니다.
CHECK_IF_SERIOUS = "다만 처벌이나 안전이 걸린 심각한 사안이라면 현지 법을 꼭 한 번 더 확인해 주세요."
MORE_INFO = f"더 알아보고 싶다면 외교부 해외안전여행({mofa.SOURCE_URL})에서 한 번 더 확인할 수 있어요."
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


# 여권을 잃어버렸을 때 공관 연락처 앞에 붙이는 안내. 여권 재발급은 한국 공관의 업무입니다.
PASSPORT_LOST = (
    "여권을 잃어버리거나 도난당하면 그 나라에 있는 대한민국 공관에서 여권을 다시 발급받아야 합니다. "
    "아래 공관에 연락하세요."
)
# 도난·체포·사고 질문: FCDO 문서(현지 대응)와 한국 공관 연락처를 함께 넣을 때 붙이는 지시문.
EMBASSY_NOTE = (
    "{numbers}은 그 나라에 있는 대한민국 공관 연락처입니다. 사용자는 한국인입니다. "
    "경찰 신고, 현지 긴급 전화번호, 현지 법과 절차 같은 현지 대응은 나머지 문서에서 답하고, "
    "대사관·영사관에 연락하라는 부분은 {numbers}의 대한민국 공관 이름과 전화번호로 안내하세요. "
    "영국 대사관·영사관·FCDO 연락처는 옮기지 마세요."
)


# LLM이 답변에서 공관 안내를 빠뜨려도 화면에 항상 함께 보이도록 고정 안내로도 붙입니다.
EMBASSY_NOTICE = "도움이 필요하면 한국 공관에 연락하세요: {where} · 외교부 영사콜센터(24시간) {call_center}"


def embassy_notices(question_type: str, country_slugs: list[str]) -> list[str]:
    if question_type != "incident":
        return []
    contacts = [contact for contact in map(mofa.embassy_contact, country_slugs) if contact]
    where = ", ".join(contacts) if contacts else "가까운 대한민국 공관"
    return [EMBASSY_NOTICE.format(where=where, call_center=mofa.CALL_CENTER)]


def mofa_topics(question: str, question_type: str = "other") -> list[str]:
    topics = [topic for topic, words in TOPIC_WORDS.items() if words.search(question)]
    # 여권 분실은 "대사관"이라는 말이 없어도 한국 공관 연락처로 답합니다.
    if question_type == "passport_lost" and "embassy" not in topics:
        topics.append("embassy")
    # 도난·체포·사고는 현지 대응(FCDO)과 공관 연락처를 함께 보여 주므로 외교부 데이터만으로 답하지 않습니다.
    if question_type == "incident" and topics == ["embassy"]:
        return []
    # 단어는 없지만 LLM이 비자·입국 유형으로 본 질문(예: 후속 질문 "거기는 며칠 있을 수 있어?")은 입국 요건으로 봅니다.
    if not topics and question_type == "visa":
        topics = ["entry_visa"]
    return topics

# stream_usage: 스트리밍 응답 끝에 토큰 수를 받아 하루 비용 상한(limits.py)에 더합니다.
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0, stream_usage=True, callbacks=[usage_tracker])

logger = logging.getLogger(__name__)
# 질문 하나가 단계별로 몇 초 걸렸는지 모읍니다. stream()이 만들고 prepare()가 채웁니다.
_timings: ContextVar[dict | None] = ContextVar("travel_timings", default=None)

answer_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "당신은 해외여행자가 현지 법과 주의사항을 미리 알 수 있게 돕는 AI입니다.\n"
        "오직 아래 참고 문서(영국 FCDO 해외여행 권고. 영어 원문이거나 그 한국어 번역)만 사실의 근거로 사용하고, 한국어로 답하세요.\n"
        "- 벌금 액수, 금지 품목, 처벌 수준처럼 구체적인 내용은 문서에 있는 그대로 옮기세요. 추측하지 마세요.\n"
        "- 문서에 불법이거나 처벌이 크다고 적힌 행동은 강조하되, 문서의 표현 수준을 바꾸지 마세요 "
        "('허가가 필요하다', '규제된다'를 '불법'이라고 쓰지 않기).\n"
        "- 문서에 없는 조언, 결론, 일반 상식을 덧붙이지 마세요.\n"
        "- 사용자는 한국인입니다. 문서의 'UK driving licence'처럼 영국에 한정된 표현은 "
        "'자국 운전면허증'처럼 풀어 쓰고, 영국 안에서만 해당하는 절차는 옮기지 마세요.\n"
        "- 처방전, 서류, 약 포장처럼 누구나 똑같이 챙기는 준비물과 절차는 '영국'이나 '자국'을 붙이지 말고 "
        "일반 표현으로 쓰세요. 'UK prescription'은 '영문 처방전', 'medicines prescribed or bought in the UK'는 '처방받거나 구매한 약'이라고 쓰세요.\n"
        "- 비자·입국 요건과 운전면허 요건은 영국 국민 기준으로 쓰인 내용이므로, "
        "그 부분을 답할 때는 '영국 국민 기준'이라고 밝히고 한국 국민은 다를 수 있다고 알려 주세요.\n"
        "- 예절·문화·주의할 점처럼 폭넓게 물으면 참고 문서에 있는 현지 법과 문화 차이 항목을 정리해 답하세요.\n"
        "- 질문이 '한국과 비교해서'처럼 참고 문서에 없는 나라와의 비교를 요구해도 보류하지 마세요. "
        "문서에 있는 나라의 현지 법과 문화 차이를 평소처럼 인용 번호와 함께 정리해 답하고 "
        "(문서에 없는 그 나라에 대해서는 아무것도 쓰지 않기), 맨 끝에 "
        "'한국과의 비교는 이 문서에서 확인할 수 없습니다.' 한 문장만 덧붙이세요. "
        "이 경우 answerable은 true입니다.\n"
        "- 참고 문서에 근거가 없으면 확인할 수 없다고 답하고 answerable을 false로 하세요.\n"
        "- 인용 번호는 참고 문서의 [문서 N] 번호를 사용하세요.\n\n"
        "이전 대화:\n{history}\n\n"
        "참고 문서:\n{context}"
    ),
    ("human", "{question}"),
])

# /travel/chat 과 /travel/chat/stream 이 함께 쓰는 프롬프트입니다 (ask 는 stream 의 결과를 모읍니다).
# 스트리밍은 구조화 출력(answerable, citations)을 쓸 수 없어서 글 안에 표시를 남기게 합니다.
# 근거가 없으면 NO_ANSWER_MARK 한 단어만 쓰게 하고, 인용은 문장 끝 [1] 표시로 받습니다.
NO_ANSWER_MARK = "NO_ANSWER"
stream_prompt = ChatPromptTemplate.from_messages([
    answer_prompt.messages[0],
    (
        "system",
        "출력 형식: JSON이 아니라 일반 글로 답하세요.\n"
        "- 먼저 참고 문서에 이 질문에 답할 근거가 있는지 판단하세요.\n"
        f"- 근거가 없으면 설명이나 추측을 쓰지 말고 {NO_ANSWER_MARK} 한 단어만 출력하고 끝내세요.\n"
        f"- 근거가 있으면 문서에 있는 내용만 답하고, {NO_ANSWER_MARK} 는 쓰지 마세요.\n"
        "- 각 문장이나 항목 끝에 근거가 된 참고 문서 번호를 [1], [2]처럼 붙이세요."
    ),
    answer_prompt.messages[1],
])
# run_name: LangSmith 추적에서 답변 생성 단계가 이 이름으로 보입니다.
text_chain = (stream_prompt | llm | StrOutputParser()).with_config(run_name="travel_generate")

REFUSAL_WORDS = re.compile(r"확인할 수 없|찾을 수 없|포함되어 있지 않|나와 있지 않|언급(이|은|도)? ?없")
CITATION = re.compile(r"\[(?:문서\s*)?(\d+)\]")


def format_history(history: list[RagTurn]) -> str:
    if not history:
        return "없음"
    return "\n".join(
        f"사용자: {turn.question}\nAI: {turn.answer}" for turn in history[-6:]
    )


# 영국에서 면허를 받은 사람에게만 맞는 문장. 여러 나라 문서에 같은 문장이 반복되는데, 답변 LLM이 그대로 옮기면
# "국제운전면허증은 영국 외에서 구매할 수 없다"처럼 틀린 안내가 됩니다. 프롬프트로 막는 대신 LLM에 넘기기 전에
# 정해진 문장만 빼거나 바꿉니다. 저장된 문서와 검색, 화면의 출처는 그대로입니다.
UK_ONLY_SENTENCES = [
    (re.compile(r"You\s+(?:cannot|will\s+not\s+be\s+able\s+to)\s+(?:buy|get)\s+an\s+IDP\s+outside\s+the\s+UK\s*,?\s*"
                r"so\s+get\s+one\s+before\s+you\s+travel\s*\."),
     "Get an IDP before you travel."),
    (re.compile(r",\s*as\s+it\s+cannot\s+be\s+purchased\s+outside\s+the\s+UK"), ""),
    # 영국의 옛 종이 면허증을 카드 면허증으로 바꾸라는 안내
    (re.compile(r"If\s+you\s+still\s+have\s+a\s+paper\s+driving\s+licence\s*,[^.]*\."), ""),
    # 영국에 등록된 차에 붙이는 UK 스티커
    (re.compile(r"(?:If\s+you\s+bring\s+your\s+own\s+car,\s+check\s+if\s+you|Check\s+if\s+you|You\s+may)"
                r"\s+need\s+a\s+UK\s+sticker[^.]*\."), ""),
]


def drop_uk_only(text: str) -> str:
    for pattern, replacement in UK_ONLY_SENTENCES:
        text = pattern.sub(replacement, text)
    return text


def text_for_llm(doc, license_slugs) -> str:
    # 미리 번역해 둔 문단(담배·술·마약)은 한국어 번역을 넘깁니다. 검색과 화면의 출처는 영어 원문 그대로입니다.
    korean = translation.korean_for(doc)
    if korean:
        return doc.page_content.split("\n", 1)[0] + "\n" + korean
    text = drop_uk_only(doc.page_content)
    if doc.metadata.get("country_slug") in license_slugs and not doc.metadata.get("korean_license"):
        text = driving_license.drop_uk_license(text)
    return text


def format_documents(documents) -> str:
    # 한국 면허 표가 들어 있는 나라는 FCDO 문서의 영국 면허 문장을 뺍니다.
    license_slugs = {doc.metadata["country_slug"] for doc in documents if doc.metadata.get("korean_license")}
    return "\n\n".join(
        f"[문서 {i}] {doc.metadata['country']} / {doc.metadata['section']} "
        f"(업데이트: {doc.metadata.get('updated_at', '')[:10]})\n{text_for_llm(doc, license_slugs)}"
        for i, doc in enumerate(documents, start=1)
    )


def format_context(documents, search_info) -> str:
    """참고 문서 글. 질문이 묻는 주제가 문서에 없으면 그 사실을 끝에 적어 LLM이 지어내지 않게 합니다."""
    context = format_documents(documents)
    note = driving_license.context_note(documents)
    if note:
        context += "\n\n" + note
    embassies = [f"[문서 {i}]" for i, doc in enumerate(documents, start=1) if doc.metadata.get("korean_embassy")]
    if embassies:
        context += "\n\n" + EMBASSY_NOTE.format(numbers=", ".join(embassies))
    missing = search_info.get("missing_topics")
    if missing:
        context += "\n\n" + MISSING_NOTE.format(topics=", ".join(missing))
    return context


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


def retrieve_for(plan, country_slugs, mode, top_k):
    """검색 계획대로 문서를 찾습니다. 넓은 안전 질문은 범죄 문단 뒤에 건강·자연재해 문단을 덧붙입니다."""
    if not plan.extra_query:
        return retrieve(plan.query, country_slugs, mode, top_k)
    extra_count = min(EXTRA_DOCUMENTS, top_k - 1)
    documents = retrieve(plan.query, country_slugs, mode, top_k - extra_count)
    seen = {doc.metadata["chunk_id"] for doc in documents}
    extras = [
        doc for doc in retrieve(plan.extra_query, country_slugs, mode, top_k)
        if doc.metadata["chunk_id"] not in seen
    ]
    return documents + extras[:extra_count]


@traceable(name="travel_prepare", run_type="chain")
async def prepare(question, history, country, mode, top_k):
    history_text = format_history(history)
    timings = _timings.get()
    if timings is None:
        timings = {}
    started = time.perf_counter()
    plan = await make_plan(question, history_text)
    timings["plan"] = time.perf_counter() - started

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
        # "싱가폴"처럼 표기가 조금 다른 이름은 LLM이 짚은 단어(country_mentions)로 확인합니다.
        mentions = plan.country_mentions
        country_slugs = [
            slug for slug in llm_slugs
            if any(mentioned(text, slug, mentions) for text in asked)
        ]
        unverified = [slug for slug in llm_slugs if slug not in country_slugs]
        inherited = any(not mentioned(question, slug, mentions) for slug in country_slugs)

    # LLM에게 묻기 전에, 외교부 데이터로 답할 질문과 보류할 질문을 먼저 가려냅니다.
    topics = mofa_topics(question, plan.question_type)

    refusal = None
    direct = None
    # 화면이 구분해서 보여 줄 수 있게 보류(abstain)와 되묻기(clarify)를 나눕니다.
    outcome = "answer"
    if unmatched and not country_slugs:
        # 나라 필터 없이 전체를 검색하면 이름이 비슷한 다른 나라 문서로 답하게 됩니다.
        refusal = UNKNOWN_COUNTRY.format(names=", ".join(unmatched))
        outcome = "abstain"
    elif unverified and not country_slugs:
        refusal = COUNTRY_UNVERIFIED
        outcome = "clarify"
    elif not country_slugs:
        # 나라를 모르면 전체에서 검색하지 않고 되묻습니다.
        refusal = COUNTRY_NEEDED if topics else COUNTRY_ASK
        outcome = "clarify"
    elif topics:
        direct = mofa.answer(topics, country_slugs, question)
        if plan.question_type == "passport_lost" and direct["answerable"]:
            direct["answer"] = f"{PASSPORT_LOST}\n\n{direct['answer']}"

    started = time.perf_counter()
    # 담배·술 버튼 질문은 미리 정한 검색어로 단계 검색을 합니다 (guide.STAGED).
    staged = None if refusal or direct else staged_topic(question)
    stages = []
    if staged:
        documents, stages = await asyncio.to_thread(staged_retrieve, staged, country_slugs, mode)
        if not documents:
            # 문서 전체를 훑고도 없으면 LLM에 넘기지 않습니다. 관계없는 문단을 주면 지어내서 답했습니다 (대만 담배).
            refusal = " ".join([
                TOPIC_ABSENT.format(
                    country=", ".join(display_name(slug) for slug in country_slugs), topic=staged["name"]
                ),
                MORE_INFO,
            ])
            outcome = "abstain"
    else:
        documents = [] if refusal or direct else await asyncio.to_thread(
            retrieve_for, plan, country_slugs, mode, top_k
        )
    timings["search"] = time.perf_counter() - started

    missing = missing_topics(question, documents) if documents else []

    # 운전 질문이면 한국 면허 기준 표의 값을 참고 문서 맨 앞에 넣습니다. FCDO의 면허 이야기는 영국 면허 기준입니다.
    licenses = [] if refusal or direct else driving_license.license_documents(question, country_slugs)
    licensed = {doc.metadata["country_slug"] for doc in licenses if not doc.metadata.get("fcdo_basis")}
    # 도난·체포·사고 질문이면 한국 공관 연락처를 참고 문서 맨 앞에 넣습니다. FCDO의 대사관 안내는 영국 대사관입니다.
    embassies = (
        mofa.embassy_documents(country_slugs)
        if plan.question_type == "incident" and not (refusal or direct) else []
    )
    documents = embassies + licenses + documents

    search_info = {
        "countries": country_slugs,
        # 화면의 추천 질문("태국의 운전 규정")에 쓰는 한국어 나라 이름입니다.
        "country_labels": [display_name(slug) for slug in country_slugs],
        # 한국 법처럼 FCDO 문서에 없는 부분의 고정 안내. 나라를 알 때만 붙입니다.
        # 면허 안내는 한국 면허 표에 없는 나라만, 그 나라에 있는 한국 대사관 연락처와 함께 붙입니다.
        "notices": territory_notices(question, country_slugs)
        + embassy_notices("other" if direct else plan.question_type, country_slugs)
        + notices_for(
            question, unlisted=[slug for slug in country_slugs if slug not in licensed]
        ) if country_slugs else [],
        # 상비약 질문이면 이 나라 문서에 이름이 적힌 약 성분. 화면은 답변보다 먼저 보여 줍니다.
        "ingredients": [] if direct else ingredient_notes(question, country_slugs),
        "missing_topics": missing,
        "english_query": " | ".join(staged["queries"]) if staged else plan.query,
        # 단계 검색을 했으면 단계마다 받은 문단 제목 (확인용)
        "stages": stages,
        "unmatched_countries": unmatched,
        "unverified_countries": unverified,
        "inherited_country": inherited,
        "nationality_dependent": bool(topics),
        "source": "mofa" if direct else "fcdo",
        "mofa_topics": topics,
        "question_type": plan.question_type,
        "outcome": outcome,
    }
    return documents, history_text, search_info, refusal or NO_ANSWER, direct


@traceable(name="travel_chat", run_type="chain")
async def ask(question, history, country=None, mode="hybrid", top_k=5):
    """/travel/chat 용. 화면이 쓰는 stream()을 끝까지 돌려서 한 덩어리로 모읍니다.

    예전에는 여기만 다른 프롬프트(구조화 출력)를 써서, 평가 결과가 실제 화면과 달랐습니다.
    이제 프롬프트, NO_ANSWER 규칙, 보류 판정이 모두 stream()과 같습니다.
    """
    answer = ""
    sources = []
    search_info = {}
    done = {}
    async for item in stream(question, history, country, mode, top_k):
        event, data = item["event"], item["data"]
        if event == "search":
            search_info = data
        elif event == "sources":
            sources = data
        elif event == "delta":
            answer += data["content"]
        elif event in ("abstain", "clarify"):
            # 화면처럼, 이미 받은 글이 있어도 안내 문구로 바꿉니다.
            answer = data["message"]
        elif event == "done":
            done = data

    return {
        "answer": answer,
        "answerable": done.get("outcome") == "answer",
        "citations": done.get("citations", []),
        "sources": sources,
        "search": search_info,
        "license": done.get("license", LICENSE_NOTICE),
    }


def license_text_for(documents) -> str:
    """답변 아래 출처 문구. 한국 면허 표를 함께 썼으면 그 출처도 적습니다."""
    if any(doc.metadata.get("korean_license") and not doc.metadata.get("fcdo_basis") for doc in documents):
        return f"{LICENSE_NOTICE} {driving_license.LICENSE_NOTICE}"
    if any(doc.metadata.get("korean_embassy") for doc in documents):
        return f"{LICENSE_NOTICE} {mofa.LICENSE_NOTICE}"
    return LICENSE_NOTICE


def cited_numbers(text: str, count: int) -> list[int]:
    numbers = []
    for match in CITATION.finditer(text):
        number = int(match.group(1))
        if 1 <= number <= count and number not in numbers:
            numbers.append(number)
    return numbers


def not_found_message(notices) -> str:
    """나라는 찾았고 그 나라 문서도 검색했지만 답이 없을 때의 안내.

    마약의 고정 안내(notices)나 상비약 성분 안내(ingredients)가 함께 나갈 때, 그리고 전자담배처럼
    질문이 묻는 주제가 검색된 문서에 없을 때(missing_topics)는 "문제 되는 규정은 없을 가능성이 높아요"를 뺍니다.
    """
    sentences = [NOT_FOUND, MORE_INFO] if notices else [NOT_FOUND, LIKELY_FINE, CHECK_IF_SERIOUS, MORE_INFO]
    return " ".join(sentences)


def held_back(text: str) -> int:
    """text의 끝이 '[NO_ANSWER' 의 앞부분과 겹치는 길이. 겹치지 않으면 0."""
    mark = "[" + NO_ANSWER_MARK
    for size in range(min(len(mark), len(text)), 0, -1):
        tail = text[-size:]
        if mark.startswith(tail) or NO_ANSWER_MARK.startswith(tail):
            return size
    return 0


def trace_summary(events: list[dict]) -> dict:
    """LangSmith 추적에 남길 stream()의 결과. 이벤트 전체 대신 결과 종류, 답변 글, 인용 번호만 남깁니다."""
    answer = ""
    done = {}
    for item in events:
        if item["event"] == "delta":
            answer += item["data"]["content"]
        elif item["event"] in ("abstain", "clarify"):
            answer = item["data"]["message"]
        elif item["event"] == "done":
            done = item["data"]
    return {"outcome": done.get("outcome"), "source": done.get("source"), "citations": done.get("citations"), "answer": answer}


# 질문 하나가 LangSmith에서 추적 하나로 보이게 하는 맨 위 단계입니다. 아래 단계(질문 이해, 검색, 답변 생성)가 이 밑에 달립니다.
# LANGSMITH_TRACING 이 true 가 아니면 아무것도 보내지 않습니다.
@traceable(name="travel_chat_stream", run_type="chain", reduce_fn=trace_summary)
async def stream(question, history, country=None, mode="hybrid", top_k=5):
    """SSE로 보낼 이벤트를 순서대로 냅니다.

    search → sources → (delta… | abstain | clarify) → done
    - clarify: 나라를 몰라서 되묻는 경우
    - abstain: 근거가 없어 답을 보류하는 경우
    - done: 출처 종류(fcdo/mofa), 실제로 인용한 문서 번호, 라이선스 문구
    """
    # 질문 이해(plan), 검색(search), 답변 생성(generate)이 각각 몇 초 걸렸는지 서버 로그에 한 줄로 남깁니다.
    timings = {}
    _timings.set(timings)
    started = time.perf_counter()

    documents, history_text, search_info, no_answer, direct = await prepare(
        question, history, country, mode, top_k
    )

    yield {"event": "search", "data": search_info}

    def done(outcome, citations=(), license_text=LICENSE_NOTICE):
        timings["total"] = time.perf_counter() - started
        # 서버 로그와 같은 숫자를 추적에도 붙여서, LangSmith에서 결과 종류나 걸린 시간으로 걸러 볼 수 있게 합니다.
        run = get_current_run_tree()
        if run:
            run.add_metadata({
                "outcome": outcome,
                "source": search_info.get("source"),
                **{f"seconds_{name}": round(seconds, 2) for name, seconds in timings.items()},
            })
        logger.info(
            "travel timing %s outcome=%s source=%s",
            " ".join(f"{name}={seconds:.2f}s" for name, seconds in timings.items()),
            outcome,
            search_info.get("source"),
        )
        return {
            "event": "done",
            "data": {
                "outcome": outcome,
                "source": search_info["source"],
                "citations": list(citations),
                "license": license_text,
            },
        }

    if direct:
        if not direct["answerable"]:
            yield {"event": "sources", "data": []}
            yield {"event": "abstain", "data": {"message": direct["answer"]}}
            yield done("abstain", license_text=mofa.LICENSE_NOTICE)
            return
        # 외교부 답변은 LLM을 거치지 않으므로 한 번에 보냅니다.
        yield {"event": "sources", "data": direct["sources"]}
        yield {"event": "delta", "data": {"content": direct["answer"]}}
        yield done("answer", direct["citations"], mofa.LICENSE_NOTICE)
        return

    yield {"event": "sources", "data": make_sources(documents)}

    if not documents:
        outcome = "clarify" if search_info["outcome"] == "clarify" else "abstain"
        yield {"event": outcome, "data": {"message": no_answer}}
        yield done(outcome)
        return

    # 모델이 답 대신(또는 답 끝에) NO_ANSWER_MARK를 쓰면 보류로 바꿉니다.
    # 표시 단어가 화면에 비치지 않게, 그 단어의 앞부분일 수 있는 끝자락은 붙잡아 둡니다.
    answer = ""
    sent = 0
    generate_started = time.perf_counter()
    async for chunk in text_chain.astream({
        "history": history_text,
        "context": format_context(documents, search_info),
        "question": question,
    }):
        if chunk and "first_token" not in timings:
            timings["first_token"] = time.perf_counter() - generate_started
        answer += chunk
        if NO_ANSWER_MARK in answer:
            break
        safe = len(answer) - held_back(answer)
        if safe > sent and answer[:safe].strip():
            yield {"event": "delta", "data": {"content": answer[sent:safe]}}
            sent = safe
    timings["generate"] = time.perf_counter() - generate_started

    citations = cited_numbers(answer, len(documents))
    # 모델이 표시 단어 대신 "확인할 수 없습니다"라고 풀어 쓸 때가 있습니다.
    # 인용이 하나도 없으면서 그렇게 말하면 답이 아니라 보류입니다.
    refused = not citations and REFUSAL_WORDS.search(answer)

    if NO_ANSWER_MARK in answer or not answer.strip() or refused:
        # 이미 일부를 보냈더라도 화면은 abstain 안내로 바꿔 보여 줍니다.
        yield {"event": "abstain", "data": {"message": not_found_message(
            search_info.get("notices") or search_info.get("ingredients") or search_info.get("missing_topics")
        )}}
        yield done("abstain")
        return

    if sent < len(answer):
        yield {"event": "delta", "data": {"content": answer[sent:]}}
    yield done("answer", citations, license_text_for(documents))
