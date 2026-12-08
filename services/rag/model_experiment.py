import asyncio
from functools import lru_cache
from time import perf_counter

from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI

from schemas.rag import RagAnswer
from services.rag.local_store import get_local_store


answer_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "당신은 사내 규정에 답변하는 AI입니다.\n"
        "오직 아래 참고 문서만 사실의 근거로 사용하세요.\n"
        "근거가 없으면 확인할 수 없다고 답하세요.\n"
        "인용 번호는 참고 문서의 [문서 N] 번호를 사용하세요.\n\n"
        "참고 문서:\n{context}"
    ),
    ("human", "{question}"),
])


@lru_cache(maxsize=2)
def get_llm(provider: str):
    if provider == "openai":
        return ChatOpenAI(
            model="gpt-4o-mini",
            temperature=0,
        )

    if provider == "local":
        return ChatOllama(
            model="qwen3:4b",
            temperature=0,
            reasoning=False,
            num_predict=256,
            base_url="http://localhost:11434",
        )

    raise ValueError(f"지원하지 않는 LLM: {provider}")


@lru_cache(maxsize=2)
def get_store(provider: str):
    if provider == "local":
        return get_local_store()

    if provider == "openai":
        from services.rag.vector_store import get_vector_store
        return get_vector_store()

    raise ValueError(f"지원하지 않는 임베딩: {provider}")


def format_documents(documents):
    return "\n\n".join(
        f"[문서 {i}] 출처: {doc.metadata.get('source')}\n"
        f"{doc.page_content}"
        for i, doc in enumerate(documents, start=1)
    )


async def ask_with_models(
    question: str,
    llm_provider: str,
    embedding_provider: str,
    top_k: int = 1,
) -> dict:
    store = get_store(embedding_provider)

    search_start = perf_counter()
    documents = await asyncio.to_thread(
        store.similarity_search,
        question,
        k=top_k,
    )
    retrieval_ms = (perf_counter() - search_start) * 1000

    if not documents:
        return {
            "answer": "검색된 문서가 없습니다.",
            "answerable": False,
            "citations": [],
            "sources": [],
            "retrieval_ms": round(retrieval_ms, 1),
            "generation_ms": 0.0,
        }

    llm = get_llm(llm_provider)
    chain = answer_prompt | llm.with_structured_output(
        RagAnswer,
        method="json_schema",
    )

    generation_start = perf_counter()
    result: RagAnswer = await chain.ainvoke({
        "context": format_documents(documents),
        "question": question,
    })
    generation_ms = (perf_counter() - generation_start) * 1000

    citations = [
        number for number in result.citations
        if 1 <= number <= len(documents)
    ]

    return {
        "answer": result.answer,
        "answerable": result.answerable,
        "citations": citations if result.answerable else [],
        "sources": [
            {
                "number": i,
                "metadata": doc.metadata,
                "content": doc.page_content,
            }
            for i, doc in enumerate(documents, start=1)
        ],
        "retrieval_ms": round(retrieval_ms, 1),
        "generation_ms": round(generation_ms, 1),
    }