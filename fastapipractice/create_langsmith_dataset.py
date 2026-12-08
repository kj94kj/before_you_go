from dotenv import load_dotenv

load_dotenv()

from langsmith import Client


DATASET_NAME = "fastapi-rag-step15-v1"

examples = [
    {
        "inputs": {
            "question": "신입사원은 언제 연차가 발생하나요?"
        },
        "outputs": {
            "reference_answer": "입사 후 매월 개근 시 1일의 연차가 발생한다.",
            "expected_source": "leave.txt",
        },
    },
    {
        "inputs": {
            "question": "재택근무는 주 몇 회 가능하며 승인 조건은 무엇인가요?"
        },
        "outputs": {
            "reference_answer": "주 2회 신청할 수 있고 팀장의 승인이 필요하다.",
            "expected_source": "remote.txt",
        },
    },
    {
        "inputs": {
            "question": "자기계발비는 연간 얼마까지 지원되나요?"
        },
        "outputs": {
            "reference_answer": "연간 100만원까지 지원된다.",
            "expected_source": "welfare.txt",
        },
    },
]


client = Client()

if client.has_dataset(dataset_name=DATASET_NAME):
    print(f"이미 존재하는 Dataset: {DATASET_NAME}")
else:
    dataset = client.create_dataset(
        dataset_name=DATASET_NAME,
        description="사내 규정 RAG의 기본 질문 3개",
    )
    client.create_examples(
        dataset_id=dataset.id,
        examples=examples,
    )
    print(f"Dataset 생성: {DATASET_NAME}")