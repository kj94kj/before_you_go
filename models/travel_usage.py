from datetime import date

from sqlalchemy import Date, Float, Integer
from sqlalchemy.orm import Mapped, mapped_column

from database import Base


class TravelUsageDaily(Base):
    """하루 동안 쓴 OpenAI 토큰과 추정 비용. 하루 비용 상한(services/travel/limits.py)이 읽습니다.

    무료 서버는 잠들 때마다 메모리가 지워지므로 메모리가 아니라 DB에 둡니다.
    """

    __tablename__ = "travel_usage_daily"

    # 한국 시간 기준 날짜
    day: Mapped[date] = mapped_column(Date, primary_key=True)
    llm_calls: Mapped[int] = mapped_column(Integer, default=0)
    input_tokens: Mapped[int] = mapped_column(Integer, default=0)
    output_tokens: Mapped[int] = mapped_column(Integer, default=0)
    cost_usd: Mapped[float] = mapped_column(Float, default=0.0)
