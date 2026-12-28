from typing import Literal
from uuid import UUID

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
    # 로그에만 쓰는 값: typed(직접 입력), suggested(추천 질문 클릭), persona(가상 사용자 평가)
    input_type: Literal["typed", "suggested", "persona"] = "typed"


class VisitorRequest(BaseModel):
    # Turnstile(사람 확인)을 켠 배포에서만 화면이 보냅니다.
    turnstile_token: str | None = Field(default=None, max_length=4096)


class FeedbackRequest(BaseModel):
    log_id: UUID
    rating: Literal["up", "down"]
    # 👎일 때만 쓰는 선택 항목: wrong(틀림), no_answer(답 안 함), incomplete(부족함)
    reason: Literal["wrong", "no_answer", "incomplete"] | None = None
    comment: str | None = Field(default=None, max_length=500)
