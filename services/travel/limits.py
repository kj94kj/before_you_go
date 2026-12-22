"""배포용 방어선: IP별 요청 수 제한과 하루 OpenAI 비용 상한.

링크가 퍼졌을 때 누군가 반복 호출해서 요금이 나가는 일을 막습니다.
- 요청 수 제한: IP마다 1분, 하루 횟수를 셉니다. 메모리에만 두므로 서버가 다시 켜지면 초기화됩니다.
- 하루 비용 상한: LLM 호출이 끝날 때마다 토큰 수로 비용을 계산해 DB에 더하고,
  오늘 합계가 상한을 넘으면 새 질문을 받지 않습니다. 이쪽이 마지막 방어선입니다.

값은 환경변수로 바꿉니다(.env.example 참고). 0이면 그 제한을 끕니다.
"""
import logging
import os
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime
from zoneinfo import ZoneInfo

from fastapi import HTTPException, Request
from langchain_core.callbacks import BaseCallbackHandler

from database import SessionLocal
from models.travel_usage import TravelUsageDaily


logger = logging.getLogger(__name__)

KST = ZoneInfo("Asia/Seoul")
MINUTE = 60
DAY = 24 * 60 * 60

TOO_MANY_MINUTE = "질문을 너무 빠르게 보내고 있어요. 1분쯤 뒤에 다시 시도해 주세요."
TOO_MANY_DAY = "오늘 보낼 수 있는 질문 수를 모두 썼어요. 내일 다시 이용해 주세요."
BUDGET_EXCEEDED = "오늘 준비된 사용량을 모두 써서 답변을 드릴 수 없어요. 내일 다시 이용해 주세요."


def _number(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, "") or default)
    except ValueError:
        return default


def per_minute_limit() -> int:
    return int(_number("RATE_LIMIT_PER_MINUTE", 5))


def per_day_limit() -> int:
    return int(_number("RATE_LIMIT_PER_DAY", 50))


def daily_cost_limit() -> float:
    return _number("DAILY_COST_LIMIT_USD", 1.0)


def cost_of(input_tokens: int, output_tokens: int) -> float:
    """토큰 수를 달러로. 기본값은 gpt-4o-mini 가격(100만 토큰당 입력 0.15, 출력 0.60달러)입니다."""
    input_price = _number("OPENAI_INPUT_PRICE_PER_1M", 0.15)
    output_price = _number("OPENAI_OUTPUT_PRICE_PER_1M", 0.60)
    return (input_tokens * input_price + output_tokens * output_price) / 1_000_000


# ---------- IP별 요청 수 제한 ----------

_hits: dict[str, deque] = {}
_lock = threading.Lock()


def client_ip(request: Request) -> str:
    # Render 같은 프록시 뒤에서는 실제 사용자 주소가 X-Forwarded-For 맨 앞에 옵니다.
    # 이 값은 사용자가 꾸며 보낼 수도 있어서, 하루 비용 상한을 따로 둡니다.
    forwarded = request.headers.get("x-forwarded-for")
    if forwarded:
        return forwarded.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


def check_rate(ip: str, now: float | None = None) -> None:
    minute_limit, day_limit = per_minute_limit(), per_day_limit()
    if minute_limit <= 0 and day_limit <= 0:
        return
    now = time.time() if now is None else now

    with _lock:
        if len(_hits) > 10_000:
            # 오래된 주소를 지워 메모리가 계속 늘지 않게 합니다.
            for key in [key for key, hits in _hits.items() if not hits or now - hits[-1] > DAY]:
                del _hits[key]

        hits = _hits.setdefault(ip, deque())
        while hits and now - hits[0] > DAY:
            hits.popleft()

        if day_limit > 0 and len(hits) >= day_limit:
            raise HTTPException(429, TOO_MANY_DAY, headers={"Retry-After": str(DAY)})
        recent = sum(1 for hit in hits if now - hit < MINUTE)
        if minute_limit > 0 and recent >= minute_limit:
            raise HTTPException(429, TOO_MANY_MINUTE, headers={"Retry-After": str(MINUTE)})
        hits.append(now)


def reset_rate() -> None:
    with _lock:
        _hits.clear()


# ---------- 하루 비용 상한 ----------

def today() -> date:
    return datetime.now(KST).date()


def spent_today() -> float:
    with SessionLocal() as db:
        row = db.get(TravelUsageDaily, today())
        return row.cost_usd if row else 0.0


def check_budget() -> None:
    limit = daily_cost_limit()
    if limit <= 0:
        return
    try:
        spent = spent_today()
    except Exception:
        # 사용량을 못 읽었다고 답변까지 막지는 않습니다. 서버 로그에 남깁니다.
        logger.exception("travel usage read failed")
        return
    if spent >= limit:
        logger.warning("daily cost limit reached: %.4f / %.2f USD", spent, limit)
        raise HTTPException(429, BUDGET_EXCEEDED)


def add_usage(input_tokens: int, output_tokens: int) -> None:
    """오늘 행에 토큰과 비용을 더합니다. 저장하지 못해도 답변에는 영향을 주지 않습니다."""
    try:
        with SessionLocal() as db:
            row = db.get(TravelUsageDaily, today())
            if row is None:
                row = TravelUsageDaily(
                    day=today(), llm_calls=0, input_tokens=0, output_tokens=0, cost_usd=0.0
                )
                db.add(row)
            row.llm_calls += 1
            row.input_tokens += input_tokens
            row.output_tokens += output_tokens
            row.cost_usd += cost_of(input_tokens, output_tokens)
            db.commit()
    except Exception:
        logger.exception("travel usage save failed")


# 저장은 한 줄로 세워 차례대로 합니다. 답변 스트림을 DB 쓰기로 멈추지 않고, 동시에 더하다 값이 덮이는 일도 없습니다.
_writer = ThreadPoolExecutor(max_workers=1, thread_name_prefix="travel-usage")


class UsageTracker(BaseCallbackHandler):
    """LLM 호출이 끝날 때 응답에 적힌 토큰 수를 읽어 오늘 사용량에 더합니다."""

    def on_llm_end(self, response, **kwargs):
        try:
            for generations in response.generations:
                for generation in generations:
                    usage = getattr(getattr(generation, "message", None), "usage_metadata", None)
                    if usage:
                        _writer.submit(
                            add_usage, usage.get("input_tokens", 0), usage.get("output_tokens", 0)
                        )
        except Exception:
            logger.exception("travel usage tracking failed")


usage_tracker = UsageTracker()


# ---------- 라우터에서 쓰는 의존성 ----------

def guard(request: Request) -> None:
    """LLM을 부르는 주소 앞에 둡니다. 넘으면 429와 안내 문구를 돌려줍니다."""
    check_budget()
    check_rate(client_ip(request))
