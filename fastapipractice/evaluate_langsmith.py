import asyncio

from dotenv import load_dotenv

load_dotenv()

from langchain_openai import ChatOpenAI
from langsmith import Client
from pydantic import BaseModel, Field

from services.rag.generation import ask_async


DATASET_NAME = "fastapi-rag-step15-v1"


class CorrectnessGrade(BaseModel):
    correct: bool = Field(description="기준 답변과 사실상 일치하면 true")
    reason: str = Field(description="판정 이유를 짧게 설명")


judge = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0,
).with_structured_output(
    CorrectnessGrade,
    method="json_schema",
)


async def target(inputs: dict) -> dict:
    # Dataset의 inputs에서 question을 꺼내 실제 RAG를 실행합니다.
    return await ask_async(
        question=inputs["question"],
        history=[],
        mode="hybrid",
        top_k=4,
    )


def source_hit(
    inputs: dict,
    outputs: dict,
    reference_outputs: dict,
) -> bool:
    # 정답 파일이 검색 결과에 하나라도 있는가?
    expected = reference_outputs["expected_source"]
    retrieved = {
        source["metadata"].get("source")
        for source in outputs["sources"]
    }
    return expected in retrieved


async def answer_correctness(
    inputs: dict,
    outputs: dict,
    reference_outputs: dict,
) -> bool:
    # 표현이 달라도 사실이 같을 수 있으므로 LLM으로 판정합니다.
    grade = await judge.ainvoke([
        (
            "system",
            "질문, 기준 답변, 실제 답변을 비교하세요. "
            "표현 차이는 허용하되 핵심 사실이 틀리거나 빠지면 "
            "correct=false로 판정하세요."
        ),
        (
            "human",
            f"질문: {inputs['question']}\n"
            f"기준 답변: {reference_outputs['reference_answer']}\n"
            f"실제 답변: {outputs['answer']}"
        ),
    ])
    return grade.correct


async def main():
    client = Client()

    await client.aevaluate(
        target,
        data=DATASET_NAME,
        evaluators=[
            source_hit,
            answer_correctness,
        ],
        experiment_prefix="rag-hybrid-k4",
        max_concurrency=1,
        metadata={
            "model": "gpt-4o-mini",
            "retrieval_mode": "hybrid",
            "top_k": 4,
        },
    )

    print("평가 완료: LangSmith의 Dataset → Experiments를 확인하세요.")


if __name__ == "__main__":
    asyncio.run(main())