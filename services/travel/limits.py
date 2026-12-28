"""배포용 방어선: 로그인 없는 질문 수 제한과 하루 OpenAI 비용 상한.

링크가 퍼졌을 때 누군가 반복 호출해서 요금이 나가는 일을 막습니다. 로그인은 받지 않습니다.
- 브라우저 ID: 서버가 서명해서 내주는 임의의 값. 화면이 저장해 두고 질문마다 헤더로 보냅니다. "한 사람"의 기준입니다.
- 1인 한도(시간, 하루), IP 한도(시간), 전체 한도(하루)를 DB에서 셉니다. 서버가 다시 켜져도 남습니다.
- 저장된 ID를 지우고 새로 받는 우회는, IP마다 새 ID 발급 수를 제한하고 (켜 두었다면) Turnstile 사람 확인으로 막습니다.
- 하루 비용 상한: LLM 호출이 끝날 때마다 토큰 수로 비용을 계산해 DB에 더하고,
  오늘 합계가 상한을 넘으면 새 질문을 받지 않습니다. 이쪽이 마지막 방어선입니다.

개발할 때는 RATE_LIMIT_ENABLED=false로 질문 수 제한을 모두 끕니다. 배포된 사이트에서는
X-Dev-Key 헤더가 DEV_BYPASS_KEY와 같으면 그 요청만 건너뜁니다. 하루 비용 상한은 두 경우에도 그대로 적용됩니다.

값은 환경변수로 바꿉니다(.env.example 참고). 숫자 한도는 0이면 그 제한을 끕니다.
"""
import hashlib
import hmac
import logging
import os
import secrets
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

import httpx
from fastapi import HTTPException, Request
from langchain_core.callbacks import BaseCallbackHandler
from sqlalchemy import and_, delete, or_, select

from database import SessionLocal
from models.travel_rate import TravelRateCount
from models.travel_usage import TravelUsageDaily


logger = logging.getLogger(__name__)

KST = ZoneInfo("Asia/Seoul")

TOO_MANY_HOUR = "한 시간에 보낼 수 있는 질문 수를 모두 썼어요. 잠시 뒤 다시 이용해 주세요."
TOO_MANY_DAY = "오늘 보낼 수 있는 질문 수를 모두 썼어요. 내일 다시 이용해 주세요."
TOO_MANY_IP = "이 네트워크에서 질문이 너무 많이 오고 있어요. 잠시 뒤 다시 시도해 주세요."
TOO_MANY_NEW_IDS = "새 방문 확인 요청이 너무 많아요. 한 시간쯤 뒤에 다시 시도해 주세요."
BUDGET_EXCEEDED = "오늘 준비된 사용량을 모두 써서 답변을 드릴 수 없어요. 내일 다시 이용해 주세요."
HUMAN_CHECK_FAILED = "사람 확인에 실패했어요. 화면을 새로 고친 뒤 다시 시도해 주세요."
# 화면이 이 값을 보면 브라우저 ID를 새로 받아 한 번 더 보냅니다.
VISITOR_REQUIRED = "visitor_required"


def _number(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, "") or default)
    except ValueError:
        return default


def enabled() -> bool:
    return os.getenv("RATE_LIMIT_ENABLED", "true").strip().lower() in ("1", "true", "yes", "on")


def visitor_hour_limit() -> int:
    return int(_number("RATE_LIMIT_VISITOR_PER_HOUR", 30))


def visitor_day_limit() -> int:
    return int(_number("RATE_LIMIT_VISITOR_PER_DAY", 100))


def ip_hour_limit() -> int:
    return int(_number("RATE_LIMIT_IP_PER_HOUR", 200))


def new_id_hour_limit() -> int:
    return int(_number("RATE_LIMIT_NEW_ID_PER_HOUR", 30))


def total_day_limit() -> int:
    return int(_number("RATE_LIMIT_TOTAL_PER_DAY", 2000))


def daily_cost_limit() -> float:
    return _number("DAILY_COST_LIMIT_USD", 2.0)


def cost_of(input_tokens: int, output_tokens: int) -> float:
    """토큰 수를 달러로. 기본값은 gpt-4o-mini 가격(100만 토큰당 입력 0.15, 출력 0.60달러)입니다."""
    input_price = _number("OPENAI_INPUT_PRICE_PER_1M", 0.15)
    output_price = _number("OPENAI_OUTPUT_PRICE_PER_1M", 0.60)
    return (input_tokens * input_price + output_tokens * output_price) / 1_000_000


# ---------- 브라우저 ID ----------

# VISITOR_SECRET이 없으면 서버가 켜질 때마다 새로 만듭니다. 그러면 다시 켜질 때 이전 ID가 모두 무효가 되고
# 화면이 새 ID를 받으므로 1인 한도가 초기화됩니다. 배포에서는 꼭 정해 둡니다.
_random_secret = secrets.token_bytes(32)


def _secret() -> bytes:
    value = os.getenv("VISITOR_SECRET", "").strip()
    return value.encode() if value else _random_secret


def _sign(text: str) -> str:
    return hmac.new(_secret(), text.encode(), hashlib.sha256).hexdigest()[:32]


def new_visitor_token() -> str:
    """임의의 ID와 서명. 서명이 있어서 사용자가 ID를 지어내 보낼 수 없습니다."""
    visitor_id = uuid.uuid4().hex
    return f"{visitor_id}.{_sign(visitor_id)}"


def read_visitor(token: str | None) -> str | None:
    """서명이 맞으면 ID를, 아니면 None을 돌려줍니다."""
    visitor_id, _, signature = (token or "").partition(".")
    if len(visitor_id) != 32 or not hmac.compare_digest(signature, _sign(visitor_id)):
        return None
    return visitor_id


def client_ip(request: Request) -> str:
    # Render 같은 프록시 뒤에서는 실제 사용자 주소가 X-Forwarded-For 맨 앞에 옵니다.
    # 이 값은 사용자가 꾸며 보낼 수도 있어서, 전체 한도와 하루 비용 상한을 따로 둡니다.
    forwarded = request.headers.get("x-forwarded-for")
    if forwarded:
        return forwarded.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


def _ip_key(request: Request) -> str:
    # IP를 그대로 DB에 남기지 않고, 되돌릴 수 없는 값으로 바꿔 셉니다.
    return _sign("ip:" + client_ip(request))[:16]


def has_dev_key(request: Request) -> bool:
    expected = os.getenv("DEV_BYPASS_KEY", "").strip()
    given = request.headers.get("x-dev-key", "")
    return bool(expected) and hmac.compare_digest(given.encode(), expected.encode())


# ---------- 질문 수 세기 ----------

@dataclass
class Limit:
    key: str
    period: str
    limit: int
    message: str


def hour_period(now: datetime | None = None) -> str:
    return (now or datetime.now(KST)).strftime("h%Y%m%d%H")


def day_period(now: datetime | None = None) -> str:
    return (now or datetime.now(KST)).strftime("d%Y%m%d")


_cleaned_on: date | None = None
_clean_lock = threading.Lock()


def _clean_old_rows(db) -> None:
    """이틀 지난 줄을 지웁니다. 서버가 켜져 있는 동안 하루에 한 번만 합니다."""
    global _cleaned_on
    with _clean_lock:
        if _cleaned_on == today():
            return
        _cleaned_on = today()
    db.execute(
        delete(TravelRateCount).where(
            TravelRateCount.created_at < datetime.now(KST).replace(tzinfo=None) - timedelta(days=2)
        )
    )


def take(limits: list[Limit]) -> None:
    """모두 한도 안이면 하나씩 올립니다. 하나라도 찼으면 아무것도 올리지 않고 429와 그 한도의 안내 문구를 돌려줍니다."""
    limits = [item for item in limits if item.limit > 0]
    if not limits:
        return
    try:
        with SessionLocal() as db:
            _clean_old_rows(db)
            rows = {
                (row.key, row.period): row
                for row in db.scalars(
                    select(TravelRateCount).where(
                        or_(*[
                            and_(TravelRateCount.key == item.key, TravelRateCount.period == item.period)
                            for item in limits
                        ])
                    )
                )
            }
            for item in limits:
                row = rows.get((item.key, item.period))
                if row is not None and row.count >= item.limit:
                    raise HTTPException(429, item.message)
            for item in limits:
                row = rows.get((item.key, item.period))
                if row is None:
                    db.add(TravelRateCount(
                        key=item.key, period=item.period, count=1,
                        created_at=datetime.now(KST).replace(tzinfo=None),
                    ))
                else:
                    # DB에서 더하게 해서, 동시에 온 요청이 서로의 값을 덮지 않게 합니다.
                    row.count = TravelRateCount.count + 1
            db.commit()
    except HTTPException:
        raise
    except Exception:
        # 세지 못했다고 답변까지 막지는 않습니다. 이때도 하루 비용 상한은 따로 지킵니다.
        logger.exception("travel rate count failed")


def reset_counts() -> None:
    """테스트용."""
    global _cleaned_on
    _cleaned_on = None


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


# ---------- 새 브라우저 ID 발급 ----------

TURNSTILE_VERIFY_URL = "https://challenges.cloudflare.com/turnstile/v0/siteverify"


def passed_human_check(token: str | None, ip: str) -> bool:
    """Cloudflare Turnstile 확인. TURNSTILE_SECRET_KEY가 없으면 확인하지 않고 통과시킵니다."""
    secret = os.getenv("TURNSTILE_SECRET_KEY", "").strip()
    if not secret:
        return True
    if not token:
        logger.warning("turnstile: no token from the browser")
        return False
    # 서버가 막 깨어난 직후에는 준비 작업(warmup)이 CPU를 쓰고 있어 Cloudflare 확인 요청이 늦거나 끊길 수 있습니다.
    # 연결 문제일 때만 한 번 더 해 봅니다. Cloudflare가 "아니다"라고 답한 토큰은 다시 보내지 않습니다(한 번만 쓸 수 있음).
    for attempt in range(2):
        try:
            response = httpx.post(
                TURNSTILE_VERIFY_URL,
                data={"secret": secret, "response": token, "remoteip": ip},
                timeout=20,
            )
            result = response.json()
        except Exception:
            logger.exception("turnstile verify request failed (attempt %s)", attempt + 1)
            continue
        if not result.get("success"):
            logger.warning("turnstile rejected the token: %s", result.get("error-codes"))
        return bool(result.get("success"))
    return False


def issue_visitor(request: Request, human_token: str | None = None) -> str:
    """브라우저 ID를 내줍니다. 이미 가진 ID가 유효하면 그대로 돌려주고 발급 수로 세지 않습니다."""
    current = request.headers.get("x-visitor-id")
    if read_visitor(current):
        return current
    if enabled() and not has_dev_key(request):
        take([Limit("new:" + _ip_key(request), hour_period(), new_id_hour_limit(), TOO_MANY_NEW_IDS)])
        if not passed_human_check(human_token, client_ip(request)):
            raise HTTPException(403, HUMAN_CHECK_FAILED)
    return new_visitor_token()


# ---------- 라우터에서 쓰는 의존성 ----------

def guard(request: Request) -> None:
    """LLM을 부르는 주소 앞에 둡니다. 넘으면 429와 안내 문구를 돌려줍니다."""
    check_budget()
    if not enabled() or has_dev_key(request):
        return
    visitor = read_visitor(request.headers.get("x-visitor-id"))
    if visitor is None:
        raise HTTPException(401, VISITOR_REQUIRED)
    take([
        Limit("v:" + visitor, hour_period(), visitor_hour_limit(), TOO_MANY_HOUR),
        Limit("v:" + visitor, day_period(), visitor_day_limit(), TOO_MANY_DAY),
        Limit("ip:" + _ip_key(request), hour_period(), ip_hour_limit(), TOO_MANY_IP),
        Limit("all", day_period(), total_day_limit(), BUDGET_EXCEEDED),
    ])
