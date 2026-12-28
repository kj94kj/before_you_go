import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from services.travel import limits, qa_log


@pytest.fixture(autouse=True)
def log_engine(monkeypatch):
    """테스트 질문이 실제 DB의 travel_qa_log에 쌓이지 않도록 메모리 DB로 바꿉니다.

    테이블은 만들지 않습니다. 로그를 확인하는 테스트(test_travel_feedback.py)만 만들어 쓰고,
    나머지 테스트에서는 로그 저장이 실패해도 답변이 그대로 나가는지 함께 확인하는 셈이 됩니다.
    """
    engine = create_engine(
        "sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool
    )
    monkeypatch.setattr(qa_log, "SessionLocal", sessionmaker(bind=engine))
    # 사용량도 실제 DB에 쌓지 않습니다. 질문 수 제한과 비용 상한은 꺼 두고, 확인하는 테스트(test_travel_limits.py)만 켭니다.
    monkeypatch.setattr(limits, "SessionLocal", sessionmaker(bind=engine))
    monkeypatch.setenv("RATE_LIMIT_ENABLED", "false")
    monkeypatch.setenv("DAILY_COST_LIMIT_USD", "0")
    for name in ("DEV_BYPASS_KEY", "TURNSTILE_SECRET_KEY"):
        monkeypatch.delenv(name, raising=False)
    limits.reset_counts()
    return engine
