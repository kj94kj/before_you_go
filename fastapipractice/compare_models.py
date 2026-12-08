import asyncio

from dotenv import load_dotenv

load_dotenv()

from services.rag.model_experiment import ask_with_models


CASES = [
    (
        "신입사원은 언제 연차가 발생하나요?",
        "leave.txt",
        "매월 개근 시 1일",
    ),
    (
        "재택근무는 주 몇 회 가능한가요?",
        "remote.txt",
        "주 2회",
    ),
    (
        "자기계발비는 연간 얼마까지 지원되나요?",
        "welfare.txt",
        "연간 100만원",
    ),
]

CONFIGS = [
    ("openai", "openai"),
    ("local", "openai"),
    ("openai", "local"),
    ("local", "local"),
]


async def main():
    for llm_provider, embedding_provider in CONFIGS:
        label = f"LLM={llm_provider}, 임베딩={embedding_provider}"
        print(f"\n=== {label} ===")

        # 모델 로딩 시간을 본 측정에서 분리합니다.
        await ask_with_models(
            "연차는 어디에서 신청하나요?",
            llm_provider,
            embedding_provider,
            top_k=1,
        )

        hits = 0
        search_times = []
        generation_times = []

        for question, expected_source, reference in CASES:
            result = await ask_with_models(
                question,
                llm_provider,
                embedding_provider,
                top_k=1,
            )

            sources = [
                item["metadata"].get("source")
                for item in result["sources"]
            ]
            hit = expected_source in sources
            hits += int(hit)
            search_times.append(result["retrieval_ms"])
            generation_times.append(result["generation_ms"])

            print("질문:", question)
            print("기준 사실:", reference)
            print("검색 문서:", sources, "| 정답 문서 포함:", hit)
            print("생성 답변:", result["answer"])
            print(
                "검색 ms:", result["retrieval_ms"],
                "| 생성 ms:", result["generation_ms"],
            )
            print()

        print("정답 문서 검색:", f"{hits}/{len(CASES)}")
        print("평균 검색 ms:", round(sum(search_times) / len(CASES), 1))
        print("평균 생성 ms:", round(sum(generation_times) / len(CASES), 1))


if __name__ == "__main__":
    asyncio.run(main())