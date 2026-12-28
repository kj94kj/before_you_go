"""LangSmith 추적이 켜져 있는지 서버가 켜질 때 로그 한 줄로 알려 줍니다.

추적 자체는 각 단계의 @traceable 이 합니다 (generation.py, retrieval.py). 여기서는 설정만 확인합니다.
환경변수 LANGSMITH_TRACING=true 와 LANGSMITH_API_KEY 가 있어야 보내고, 없으면 아무것도 보내지 않습니다.
"""
import logging
import os

from langsmith import utils


logger = logging.getLogger(__name__)


def status() -> dict:
    enabled = utils.tracing_is_enabled() is True
    return {
        "enabled": enabled,
        "project": utils.get_tracer_project() if enabled else None,
        "has_key": bool(os.getenv("LANGSMITH_API_KEY") or os.getenv("LANGCHAIN_API_KEY")),
    }


def log_status() -> dict:
    current = status()
    if not current["enabled"]:
        logger.info("travel tracing off")
    elif not current["has_key"]:
        # 키 없이 켜면 보내기가 계속 실패하면서 경고만 쌓입니다. 답변에는 영향이 없습니다.
        logger.warning("travel tracing on but LANGSMITH_API_KEY is missing: nothing will be recorded")
    else:
        logger.info("travel tracing on project=%s", current["project"])
    return current
