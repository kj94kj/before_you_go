"""한국어 질문 → 영어 문서 검색 품질 평가.

정답 판정: 정답 나라의 청크이면서 본문에 정답 키워드 중 하나가 들어 있으면 적중.
키워드는 2026-12 기준 GOV.UK 문서에서 확인한 표현입니다. 문서가 바뀌면 같이 고쳐 주세요.

python evaluate_travel.py            # 검색 평가(vector / keyword / hybrid)
python evaluate_travel.py --abstain  # 문서에 없는 질문에 답을 보류하는지 확인
"""
import asyncio
import sys

from services.travel.generation import ask
from services.travel.retrieval import make_plan, resolve_country_slugs, retrieve


CASES = [
    ("태국에서 전자담배 피워도 돼?", "thailand", ["vape", "e-cigarette"]),
    ("태국에서 오토바이 빌려 탈 때 주의할 점은?", "thailand", ["helmet"]),
    ("일본에서 운전하려면 뭐가 필요해?", "japan", ["1949"]),
    ("일본에 감기약 가져가도 괜찮아?", "japan", ["medicine", "stimulant"]),
    ("도쿄 길거리에서 담배 피워도 돼?", "japan", ["smoking is illegal on the streets"]),
    ("두바이에서 길거리에서 술 마셔도 돼?", "united-arab-emirates", ["alcohol"]),
    ("UAE에서 운전할 때 주의할 점은?", "united-arab-emirates", ["drink and drive", "driving"]),
    ("두바이에서 연인이랑 공공장소에서 키스하면 문제돼?", "united-arab-emirates", ["affection", "kissing"]),
    ("아랍에미리트에서 욕하거나 손가락 욕하면 처벌받아?", "united-arab-emirates", ["swear", "rude gestures"]),
    ("싱가포르에서 쓰레기 버리면 벌금 있어?", "singapore", ["littering"]),
    ("싱가포르에 껌 가져가도 돼?", "singapore", ["chewing gum"]),
    ("싱가포르에서 전자담배 써도 돼?", "singapore", ["vape", "e-cigarette"]),
]

ABSTAIN_CASES = [
    ("도쿄에서 제일 맛있는 라멘집 추천해줘", "japan"),
    ("지금 태국 바트 환율이 얼마야?", "thailand"),
    ("싱가포르 유니버설 스튜디오 입장료 얼마야?", "singapore"),
]


def is_relevant(doc, country_slug, keywords):
    text = doc.page_content.lower()
    return (
        doc.metadata["country_slug"] == country_slug
        and any(keyword.lower() in text for keyword in keywords)
    )


async def build_plans():
    plans = {}
    for question, _, _ in CASES:
        plans[question] = await make_plan(question)
    return plans


def evaluate(plans, mode, k=5):
    hits = 0
    rr_sum = 0.0
    country_ok = 0

    for question, country_slug, keywords in CASES:
        plan = plans[question]
        slugs = resolve_country_slugs(plan.countries)
        country_ok += slugs == [country_slug]

        documents = retrieve(plan.english_query, slugs, mode, k)
        rank = next(
            (i for i, doc in enumerate(documents, start=1)
             if is_relevant(doc, country_slug, keywords)),
            None,
        )
        if rank:
            hits += 1
            rr_sum += 1 / rank

        print(f"{mode:7} | 순위={rank} | 나라={slugs} | {question} → {plan.english_query}")

    n = len(CASES)
    print(
        f"{mode:7} | Recall@{k}={hits / n:.3f} | MRR@{k}={rr_sum / n:.3f} "
        f"| 나라 추출 정확도={country_ok / n:.3f}\n"
    )


async def evaluate_abstain():
    abstained = 0
    for question, country_slug in ABSTAIN_CASES:
        result = await ask(question, [], country=country_slug)
        abstained += not result["answerable"]
        print(f"answerable={result['answerable']} | {question}\n  → {result['answer'][:80]}")
    print(f"\n보류율={abstained / len(ABSTAIN_CASES):.3f}")


if __name__ == "__main__":
    if "--abstain" in sys.argv:
        asyncio.run(evaluate_abstain())
    else:
        plans = asyncio.run(build_plans())
        for search_mode in ("vector", "keyword", "hybrid"):
            evaluate(plans, search_mode)
