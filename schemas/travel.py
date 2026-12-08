from typing import Literal

from pydantic import BaseModel, Field

from schemas.rag import RagTurn


class TravelRequest(BaseModel):
    question: str = Field(min_length=1)
    # 화면에서 나라를 고르게 하면 slug(예: "japan")를 직접 넘길 수 있습니다.
    # 비워 두면 질문에서 나라를 추출합니다.
    country: str | None = None
    mode: Literal["vector", "keyword", "hybrid"] = "hybrid"
    top_k: int = Field(default=5, ge=1, le=10)
    history: list[RagTurn] = Field(default_factory=list)
