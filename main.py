import logging
import os
from contextlib import asynccontextmanager

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

load_dotenv()

from database import Base, engine
from routers import travel
from services.travel import tracing, warmup


def env_flag(name: str, default: bool) -> bool:
    return os.getenv(name, str(default)).strip().lower() in ("1", "true", "yes", "on")


# 단계별 소요 시간 같은 여행 채팅 로그(INFO)가 서버 로그에 보이게 합니다. uvicorn은 자기 로그만 설정합니다.
travel_logger = logging.getLogger("services.travel")
travel_logger.setLevel(logging.INFO)
if not travel_logger.handlers:
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    travel_logger.addHandler(handler)


@asynccontextmanager
async def lifespan(app: FastAPI):
    Base.metadata.create_all(bind=engine)
    # LangSmith 추적이 켜졌는지 로그 한 줄로 남깁니다 (travel tracing on project=… / off).
    tracing.log_status()
    # 첫 질문에서만 하던 준비(문단 나누기, 문서 DB 연결)를 뒤에서 미리 합니다. 기다리지 않고 바로 포트를 엽니다.
    warmup.start()

    yield

    engine.dispose()


app = FastAPI(lifespan=lifespan)

# 화면(frontend/)에서 부르는 요청만 허용합니다. 배포에서는 CORS_ORIGINS에 화면 주소를 쉼표로 나눠 적습니다.
# 비워 두면 개발용 주소(Vite 기본 포트)만 허용합니다.
DEFAULT_ORIGINS = "http://localhost:5173,http://127.0.0.1:5173"
origins = [
    origin.strip().rstrip("/")
    for origin in (os.getenv("CORS_ORIGINS") or DEFAULT_ORIGINS).split(",")
    if origin.strip()
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_methods=["GET", "POST"],
    # X-Visitor-Id: 브라우저 ID, X-Dev-Key: 개발자 키 (services/travel/limits.py)
    allow_headers=["Content-Type", "X-Visitor-Id", "X-Dev-Key"],
)


@app.get("/health")
def health():
    """배포 플랫폼이 서버가 살아 있는지 확인하는 주소. DB나 LLM은 건드리지 않습니다."""
    return {"status": "ok"}


# 연습용 주소(todo, /llm, /rag 등)는 요청 수 제한이 없고 OpenAI를 부릅니다.
# 배포에서는 ENABLE_PRACTICE_ROUTERS=false로 꺼서 여행 채팅만 엽니다.
# 연습용 코드가 쓰는 일부 패키지는 requirements.txt에 없어서, 끄면 불러오지도 않습니다.
if env_flag("ENABLE_PRACTICE_ROUTERS", True):
    from routers.todo import router
    from routers.external import router as external_router
    from routers.llm import router as llm_router
    from routers.langchain_chat import router as langchain_router
    from routers import rag
    from routers import rag_local
    from routers import agentic_rag

    app.include_router(router)
    app.include_router(external_router)
    app.include_router(llm_router)
    app.include_router(langchain_router)
    app.include_router(rag.router)
    app.include_router(rag_local.router)
    app.include_router(agentic_rag.router)

app.include_router(travel.router)
