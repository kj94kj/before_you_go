from datetime import datetime

from sqlalchemy import DateTime, Integer, String
from sqlalchemy.orm import Mapped, mapped_column

from database import Base


class TravelRateCount(Base):
    """질문 수 세기. 한 줄이 "누가(key) 어느 시간대(period)에 몇 번(count)"입니다.

    services/travel/limits.py가 읽고 씁니다. 서버가 잠들었다 깨도 남도록 메모리가 아니라 DB에 둡니다.
    """

    __tablename__ = "travel_rate_count"

    # v:<브라우저 ID>, ip:<IP를 알아볼 수 없게 바꾼 값>, new:<같은 값>(새 ID 발급), all(전체)
    key: Mapped[str] = mapped_column(String(80), primary_key=True)
    # 한국 시간 기준. 시간 단위는 h2026122815, 하루 단위는 d20261228
    period: Mapped[str] = mapped_column(String(16), primary_key=True)
    count: Mapped[int] = mapped_column(Integer, default=0)
    # 지난 줄을 지울 때만 씁니다.
    created_at: Mapped[datetime] = mapped_column(DateTime)
