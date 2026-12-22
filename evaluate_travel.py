"""한국어 질문 → 영어 문서 검색 품질 평가.

정답 판정: 정답 나라의 청크이면서 본문에 정답 키워드 중 하나가 들어 있으면 적중.
질문과 정답은 travel_eval_cases.py 에 있습니다.

python evaluate_travel.py            # 검색 평가(vector / keyword / hybrid)
python evaluate_travel.py --abstain  # 보류해야 할 질문을 보류하는지 + 한국 국민 기준 질문을 외교부 데이터로 답하는지
python evaluate_travel.py --answer   # 답변 품질: 근거 일치도 / 답변 관련성(LLM 채점) / 인용 정확도
python evaluate_travel.py --check    # 정답 키워드가 문서에 아직 있는지 확인 (LLM·DB 불필요)

비용 줄이기 (LLM 채점이 가장 비쌉니다):
python evaluate_travel.py --answer --only 껌,japan   # 질문·나라·유형에 이 말이 들어간 문항만 실행
같은 입력의 LLM 결과(검색 계획, 답변, 채점)는 data/eval_cache.json 에 저장해 다시 씁니다.
프롬프트나 검색 결과가 바뀐 문항만 새로 호출됩니다. --no-cache 를 붙이면 전부 새로 호출합니다
(실행마다 결과가 흔들리는지 볼 때만 쓰세요).
"""
import asyncio
import atexit
import hashlib
import json
import sys
from pathlib import Path

from travel_eval_cases import ABSTAIN_CASES, FOLLOWUP_CASES, GOLD_CASES, MOFA_CASES


def is_relevant(doc, country_slug, keywords):
    text = doc.page_content.lower()
    return (
        doc.metadata["country_slug"] == country_slug
        and any(keyword.lower() in text for keyword in keywords)
    )


def find_rank(documents, expected):
    """정답 나라마다 첫 적중 순위를 구하고, 모두 찾았을 때만 가장 늦은 순위를 돌려줍니다."""
    ranks = []
    for country_slug, keywords in expected.items():
        rank = next(
            (i for i, doc in enumerate(documents, start=1)
             if is_relevant(doc, country_slug, keywords)),
            None,
        )
        if rank is None:
            return None
        ranks.append(rank)
    return max(ranks)


CACHE_FILE = Path("data/eval_cache.json")
USE_CACHE = "--no-cache" not in sys.argv
cache = json.loads(CACHE_FILE.read_text(encoding="utf-8")) if USE_CACHE and CACHE_FILE.exists() else {}
calls = {"new": 0, "cached": 0}


class CachedChain:
    """같은 입력이면 LLM을 다시 부르지 않고 저장해 둔 결과를 돌려줍니다.

    salt 에 프롬프트와 모델 이름을 넣어서, 프롬프트를 바꾸면 자동으로 새로 호출됩니다.
    """

    def __init__(self, chain, salt, output_type):
        self.chain = chain
        self.salt = salt
        self.output_type = output_type

    async def ainvoke(self, inputs, *args, **kwargs):
        text = json.dumps([self.salt, inputs], ensure_ascii=False, sort_keys=True, default=str)
        key = hashlib.sha256(text.encode("utf-8")).hexdigest()
        if USE_CACHE and key in cache:
            calls["cached"] += 1
            return self.output_type(**cache[key])
        result = await self.chain.ainvoke(inputs, *args, **kwargs)
        calls["new"] += 1
        cache[key] = result.model_dump()
        return result

    async def astream(self, inputs, *args, **kwargs):
        """글로 답하는 체인용. 조각을 모은 전체 글을 저장하고, 다음에는 한 조각으로 돌려줍니다."""
        text = json.dumps([self.salt, inputs], ensure_ascii=False, sort_keys=True, default=str)
        key = hashlib.sha256(text.encode("utf-8")).hexdigest()
        if USE_CACHE and key in cache:
            calls["cached"] += 1
            yield cache[key]["text"]
            return
        answer = ""
        try:
            async for chunk in self.chain.astream(inputs, *args, **kwargs):
                answer += chunk
                yield chunk
        finally:
            # 서비스 코드가 NO_ANSWER 를 보고 중간에 멈춰도 그때까지의 글을 저장합니다.
            calls["new"] += 1
            cache[key] = {"text": answer}


def prompt_text(prompt):
    return "".join(message.prompt.template for message in prompt.messages)


def cache_service_chains():
    """서비스 코드는 그대로 두고, 평가할 때만 검색 계획과 답변 생성 호출을 캐시로 감쌉니다."""
    from services.travel import generation, retrieval

    retrieval.plan_chain = CachedChain(
        retrieval.plan_chain,
        [prompt_text(retrieval.plan_prompt), retrieval.SearchPlan.model_json_schema(),
         retrieval.plan_llm.model_name],
        retrieval.SearchPlan,
    )
    generation.text_chain = CachedChain(
        generation.text_chain,
        [prompt_text(generation.stream_prompt), generation.llm.model_name],
        str,
    )


@atexit.register
def save_cache():
    if calls["new"]:
        CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)
        CACHE_FILE.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")
    if calls["new"] or calls["cached"]:
        print(f"\nLLM 호출: 새로 {calls['new']}번, 저장된 결과 재사용 {calls['cached']}번")


def select_cases(words):
    """--only 로 고른 문항만 남깁니다. 질문, 나라, 정답 키워드, 유형 어디에든 그 말이 있으면 고릅니다."""
    for cases in (GOLD_CASES, ABSTAIN_CASES, MOFA_CASES, FOLLOWUP_CASES):
        cases[:] = [
            case for case in cases
            if any(word.lower() in str(case).lower() for word in words)
        ]
    print(f"--only {words}: 답변 {len(GOLD_CASES)}문항, 보류 {len(ABSTAIN_CASES)}문항, 외교부 {len(MOFA_CASES)}문항, 이어지는 질문 {len(FOLLOWUP_CASES)}문항\n")


CONCURRENCY = 8  # OpenAI 속도 제한에 걸리지 않게 동시 호출 수를 제한합니다.


async def gather_limited(coroutines):
    """여러 호출을 동시에 보내되 한 번에 CONCURRENCY개까지만. 결과 순서는 입력 순서와 같습니다."""
    semaphore = asyncio.Semaphore(CONCURRENCY)

    async def run(coroutine):
        async with semaphore:
            return await coroutine

    return await asyncio.gather(*(run(c) for c in coroutines))


async def build_plans():
    from services.travel.retrieval import make_plan

    plans = await gather_limited(make_plan(question) for question, _ in GOLD_CASES)
    return {question: plan for (question, _), plan in zip(GOLD_CASES, plans)}


def evaluate(plans, mode, k=5):
    from services.travel.retrieval import resolve_country_slugs, retrieve

    hits = 0
    rr_sum = 0.0
    country_ok = 0

    for question, expected in GOLD_CASES:
        plan = plans[question]
        slugs = resolve_country_slugs(plan.countries)
        country_ok += set(slugs) == set(expected)

        documents = retrieve(plan.query, slugs, mode, k)
        rank = find_rank(documents, expected)
        if rank:
            hits += 1
            rr_sum += 1 / rank

        print(f"{mode:7} | 순위={rank} | 나라={slugs} | {question} → {plan.query}")

    n = len(GOLD_CASES) or 1
    print(
        f"{mode:7} | Recall@{k}={hits / n:.3f} | MRR@{k}={rr_sum / n:.3f} "
        f"| 나라 추출 정확도={country_ok / n:.3f}\n"
    )


async def evaluate_abstain():
    from schemas.rag import RagTurn
    from services.travel.generation import ask

    abstain_results = await gather_limited(
        ask(question, [], country=country_slug) for question, country_slug, _ in ABSTAIN_CASES
    )
    gold_results = await gather_limited(ask(question, []) for question, _ in GOLD_CASES)
    # 나라를 지정하지 않고 질문 이해 단계부터 태워서 외교부 조회로 가는지까지 봅니다.
    mofa_results = await gather_limited(ask(question, []) for question, _, _ in MOFA_CASES)
    followup_results = await gather_limited(
        ask(question, [RagTurn(question=q, answer=a) for q, a in history])
        for history, question, _, _ in FOLLOWUP_CASES
    )

    abstained = 0
    for (question, country_slug, kind), result in zip(ABSTAIN_CASES, abstain_results):
        abstained += not result["answerable"]
        print(
            f"answerable={result['answerable']} | [{kind}] {question}\n"
            f"  → {result['answer'][:80]}"
        )
    print(f"\n보류율={abstained / (len(ABSTAIN_CASES) or 1):.3f}\n")

    # 반대로, 답할 수 있는 질문을 잘못 보류하지 않는지도 봅니다.
    wrong = 0
    for (question, _), result in zip(GOLD_CASES, gold_results):
        if not result["answerable"]:
            wrong += 1
            print(f"오보류 | {question}\n  → {result['answer'][:80]}")
    print(f"\n오보류율={wrong / (len(GOLD_CASES) or 1):.3f}\n")

    # 한국 국민 기준 질문: 외교부 데이터로 답했고, 기대한 사실이 답변에 모두 있어야 정답입니다.
    correct = 0
    for (question, country_slug, facts), result in zip(MOFA_CASES, mofa_results):
        ok = (
            result["answerable"]
            and result["search"]["source"] == "mofa"
            and result["search"]["countries"] == [country_slug]
            and all(fact in result["answer"] for fact in facts)
        )
        correct += ok
        first_line = result["answer"].splitlines()[0][:80]
        print(f"{'정답' if ok else '오답'} | answerable={result['answerable']} | {question}\n  → {first_line}")
    print(f"\n외교부 조회 정답률={correct / (len(MOFA_CASES) or 1):.3f} ({correct}/{len(MOFA_CASES)})\n")

    # 이어지는 질문: 이전 대화의 나라를 이어받는지, 나라를 알 수 없으면 답하지 않는지 봅니다.
    correct = 0
    for (history, question, expected, kind), result in zip(FOLLOWUP_CASES, followup_results):
        if expected is None:
            ok = not result["answerable"]
        else:
            ok = result["answerable"] and result["search"]["countries"] == expected
        correct += ok
        first_line = result["answer"].splitlines()[0][:70]
        print(
            f"{'정답' if ok else '오답'} | [{kind}] {question} | 나라={result['search']['countries']}\n"
            f"  → {first_line}"
        )
    print(f"\n이어지는 질문 정답률={correct / (len(FOLLOWUP_CASES) or 1):.3f} ({correct}/{len(FOLLOWUP_CASES)})")


JUDGE_SYSTEM = (
    "당신은 RAG 답변을 채점합니다. 답변을 사실 주장 단위로 나누고, "
    "각 주장이 참고 문서에 근거가 있으면 supported=true, 아니면 false로 판정하세요.\n"
    "- 문서에 없는 내용, 숫자·대상·조건이 문서와 다른 내용은 false입니다 "
    "(예: 문서는 영국 국민 기준인데 답변이 한국 국민 규정이라고 말함).\n"
    "- '영국 국민 기준이며 한국 국민은 다를 수 있다', '대사관에 확인하라' 같은 "
    "안내·권유 문구는 주장으로 세지 마세요."
)


async def judge_answers(results):
    """답변의 주장이 검색된 문서에 근거하는지 LLM이 채점합니다. 답변 모델보다 큰 모델을 씁니다."""
    from langchain_openai import ChatOpenAI
    from pydantic import BaseModel

    class Claim(BaseModel):
        claim: str
        supported: bool

    class Judgement(BaseModel):
        claims: list[Claim]

    judge = CachedChain(
        ChatOpenAI(model="gpt-4o", temperature=0).with_structured_output(
            Judgement, method="json_schema"
        ),
        ["faithfulness", "gpt-4o"],
        Judgement,
    )

    def messages(result):
        context = "\n\n".join(source["content"] for source in result["sources"])
        return [
            ("system", JUDGE_SYSTEM),
            ("human", f"참고 문서:\n{context}\n\n답변:\n{result['answer']}"),
        ]

    return await gather_limited(judge.ainvoke(messages(result)) for result in results)


RELEVANCE_SYSTEM = (
    "당신은 RAG 답변을 채점합니다. 답변이 질문에 얼마나 직접 답하는지 1~5점으로 매기세요. "
    "사실이 맞는지는 보지 말고, 묻는 것에 답했는지만 보세요.\n"
    "5: 묻는 것에 바로, 빠짐없이 답함\n"
    "4: 답은 했지만 핵심이 늦게 나오거나 군더더기가 많음\n"
    "3: 일부만 답함 (예: 두 나라를 물었는데 한 나라만, 비교를 물었는데 어느 쪽인지 결론이 없음)\n"
    "2: 관련된 이야기는 하지만 묻는 것에는 답하지 않음\n"
    "1: 동문서답\n"
    "reason에는 감점 이유를 한 문장으로 쓰세요. 5점이면 빈 문자열입니다."
)


async def judge_relevance(questions, results):
    """답변이 질문에 직접 답하는지 LLM이 1~5점으로 채점합니다."""
    from langchain_openai import ChatOpenAI
    from pydantic import BaseModel, Field

    class Relevance(BaseModel):
        score: int = Field(ge=1, le=5)
        reason: str

    judge = CachedChain(
        ChatOpenAI(model="gpt-4o", temperature=0).with_structured_output(
            Relevance, method="json_schema"
        ),
        ["relevance", "gpt-4o"],
        Relevance,
    )
    return await gather_limited(
        judge.ainvoke([
            ("system", RELEVANCE_SYSTEM),
            ("human", f"질문:\n{question}\n\n답변:\n{result['answer']}"),
        ])
        for question, result in zip(questions, results)
    )


def cites_gold(result, country_slug, keywords):
    """인용한 출처 중에 정답 청크(정답 나라 + 정답 키워드)가 있는지 봅니다."""
    cited = [s for s in result["sources"] if s["number"] in result["citations"]]
    return any(
        source["url"].split("/")[4:5] == [country_slug]
        and any(keyword.lower() in source["content"].lower() for keyword in keywords)
        for source in cited
    )


async def evaluate_answers():
    from services.travel.generation import ask

    results = await gather_limited(ask(question, []) for question, _ in GOLD_CASES)
    judgements = await judge_answers(results)
    relevances = await judge_relevance([question for question, _ in GOLD_CASES], results)

    cite_ok = 0
    faith_sum = 0.0
    claim_total = 0
    claim_bad = 0
    relevance_sum = 0
    for (question, expected), result, judgement, relevance in zip(
        GOLD_CASES, results, judgements, relevances
    ):
        relevance_sum += relevance.score
        cited = all(cites_gold(result, slug, kws) for slug, kws in expected.items())
        cite_ok += cited

        claims = judgement.claims
        bad = [c.claim for c in claims if not c.supported]
        faith = 1 - len(bad) / len(claims) if claims else 1.0
        faith_sum += faith
        claim_total += len(claims)
        claim_bad += len(bad)

        print(
            f"인용={'O' if cited else 'X'} | 근거={faith:.2f} ({len(claims) - len(bad)}/{len(claims)}) "
            f"| 관련성={relevance.score} | {question}"
        )
        if not cited or bad or relevance.score < 5:
            print(f"  답변: {result['answer']}")
            print(f"  인용 {result['citations']} / 검색된 소제목 {[s['section'] for s in result['sources']]}")
        for claim in bad:
            print(f"  근거 없음: {claim}")
        if relevance.score < 5:
            print(f"  관련성 감점: {relevance.reason}")

    n = len(GOLD_CASES) or 1
    print(
        f"\n근거 일치도={faith_sum / n:.3f} (근거 없는 주장 {claim_bad}/{claim_total}) "
        f"| 답변 관련성={relevance_sum / n:.2f}/5 | 인용 정확도={cite_ok / n:.3f}"
    )


def check_keywords():
    """정답 키워드가 실제 문서 청크에 있는지 확인합니다. 문서를 새로 받은 뒤 돌려 보세요."""
    from services.travel.parse import load_all_documents

    documents = load_all_documents()
    missing = 0
    for question, expected in GOLD_CASES:
        for country_slug, keywords in expected.items():
            count = sum(is_relevant(doc, country_slug, keywords) for doc in documents)
            if count == 0:
                missing += 1
            print(f"{'없음' if count == 0 else f'{count:2}개'} | {country_slug} {keywords} | {question}")
    print(f"\n질문 {len(GOLD_CASES)}개 중 정답 청크가 없는 항목: {missing}개\n")

    # 외교부 데이터를 다시 받은 뒤에도 기대한 사실이 그대로인지 확인합니다.
    from services.travel import mofa
    from services.travel.generation import mofa_topics

    changed = 0
    for question, country_slug, facts in MOFA_CASES:
        answer = mofa.answer(mofa_topics(question, True), [country_slug], question)["answer"]
        lost = [fact for fact in facts if fact not in answer]
        changed += bool(lost)
        print(f"{'달라짐' if lost else '그대로'} | {country_slug} {lost or facts} | {question}")
    print(f"\n외교부 질문 {len(MOFA_CASES)}개 중 기대한 사실이 달라진 항목: {changed}개")


if __name__ == "__main__":
    if "--only" in sys.argv:
        select_cases(sys.argv[sys.argv.index("--only") + 1].split(","))

    if "--check" in sys.argv:
        check_keywords()
        sys.exit()

    cache_service_chains()
    if "--answer" in sys.argv:
        asyncio.run(evaluate_answers())
    elif "--abstain" in sys.argv:
        asyncio.run(evaluate_abstain())
    else:
        plans = asyncio.run(build_plans())
        for search_mode in ("vector", "keyword", "hybrid"):
            evaluate(plans, search_mode)
