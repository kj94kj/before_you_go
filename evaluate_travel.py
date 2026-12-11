"""한국어 질문 → 영어 문서 검색 품질 평가.

정답 판정: 정답 나라의 청크이면서 본문에 정답 키워드 중 하나가 들어 있으면 적중.
질문과 정답은 travel_eval_cases.py 에 있습니다.

python evaluate_travel.py            # 검색 평가(vector / keyword / hybrid)
python evaluate_travel.py --abstain  # 문서에 없는 질문에 답을 보류하는지 확인
python evaluate_travel.py --check    # 정답 키워드가 문서에 아직 있는지 확인 (LLM·DB 불필요)
"""
import asyncio
import sys

from travel_eval_cases import ABSTAIN_CASES, GOLD_CASES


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

        documents = retrieve(plan.english_query, slugs, mode, k)
        rank = find_rank(documents, expected)
        if rank:
            hits += 1
            rr_sum += 1 / rank

        print(f"{mode:7} | 순위={rank} | 나라={slugs} | {question} → {plan.english_query}")

    n = len(GOLD_CASES)
    print(
        f"{mode:7} | Recall@{k}={hits / n:.3f} | MRR@{k}={rr_sum / n:.3f} "
        f"| 나라 추출 정확도={country_ok / n:.3f}\n"
    )


async def evaluate_abstain():
    from services.travel.generation import ask

    abstain_results = await gather_limited(
        ask(question, [], country=country_slug) for question, country_slug, _ in ABSTAIN_CASES
    )
    gold_results = await gather_limited(ask(question, []) for question, _ in GOLD_CASES)

    abstained = 0
    for (question, country_slug, kind), result in zip(ABSTAIN_CASES, abstain_results):
        abstained += not result["answerable"]
        print(
            f"answerable={result['answerable']} | [{kind}] {question}\n"
            f"  → {result['answer'][:80]}"
        )
    print(f"\n보류율={abstained / len(ABSTAIN_CASES):.3f}\n")

    # 반대로, 답할 수 있는 질문을 잘못 보류하지 않는지도 봅니다.
    wrong = 0
    for (question, _), result in zip(GOLD_CASES, gold_results):
        if not result["answerable"]:
            wrong += 1
            print(f"오보류 | {question}\n  → {result['answer'][:80]}")
    print(f"\n오보류율={wrong / len(GOLD_CASES):.3f}")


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
    print(f"\n질문 {len(GOLD_CASES)}개 중 정답 청크가 없는 항목: {missing}개")


if __name__ == "__main__":
    if "--check" in sys.argv:
        check_keywords()
    elif "--abstain" in sys.argv:
        asyncio.run(evaluate_abstain())
    else:
        plans = asyncio.run(build_plans())
        for search_mode in ("vector", "keyword", "hybrid"):
            evaluate(plans, search_mode)
