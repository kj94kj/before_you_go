from fastapi import APIRouter
from pydantic import BaseModel, Field

from services.rag.model_experiment import ask_with_models


router = APIRouter(
    prefix="/rag-local",
    tags=["Local RAG"],
)


class LocalQuestion(BaseModel):
    question: str = Field(min_length=1)
    top_k: int = Field(default=1, ge=1, le=10)


@router.post("/chat")
async def chat(request: LocalQuestion):
    return await ask_with_models(
        question=request.question,
        llm_provider="local",
        embedding_provider="local",
        top_k=request.top_k,
    )