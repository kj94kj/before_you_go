import uuid
from datetime import datetime

from sqlalchemy import JSON, DateTime, String, Text, Uuid, func
from sqlalchemy.orm import Mapped, mapped_column

from database import Base


class TravelQaLog(Base):
    """여행 질문 한 건과 그 답변. 사용자가 누른 평가(👍/👎)도 같은 행에 저장합니다."""

    __tablename__ = "travel_qa_log"

    # 로그인이 없어서 이 값을 아는 화면만 평가를 남길 수 있습니다. 추측할 수 있는 1, 2, 3…을 쓰지 않습니다.
    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), index=True
    )

    question: Mapped[str] = mapped_column(Text)
    answer: Mapped[str] = mapped_column(Text, default="")
    # 나라 slug 목록 (예: ["japan"]). 나라를 못 찾은 질문은 빈 목록입니다.
    countries: Mapped[list] = mapped_column(JSON, default=list)
    # 근거의 종류(fcdo / mofa)와 검색된 문서 [{number, country, section, url, cited}]
    source: Mapped[str | None] = mapped_column(String(10))
    sources: Mapped[list] = mapped_column(JSON, default=list)
    # answer(답함) / abstain(보류) / clarify(나라 되묻기) / error(오류) / stopped(사용자가 중지)
    outcome: Mapped[str] = mapped_column(String(10))
    # typed(직접 입력) / suggested(추천 질문 클릭) / persona(가상 사용자 평가)
    input_type: Mapped[str] = mapped_column(String(10))

    # up / down. 평가하지 않았으면 비어 있습니다.
    rating: Mapped[str | None] = mapped_column(String(10))
    # 👎일 때만: wrong(틀림) / no_answer(답 안 함) / incomplete(부족함)
    reason: Mapped[str | None] = mapped_column(String(20))
    comment: Mapped[str | None] = mapped_column(Text)
