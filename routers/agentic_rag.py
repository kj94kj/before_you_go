from fastapi import APIRouter
from pydantic import BaseModel, Field

from services.agentic_rag import ask_agent


router = APIRouter(
    prefix="/agentic-rag",
    tags=["Agentic RAG"],
)


class AgentRequest(BaseModel):
    question: str = Field(min_length=1)


@router.post("/chat")
def chat(request: AgentRequest):
    return ask_agent(request.question)