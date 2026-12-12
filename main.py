from contextlib import asynccontextmanager

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

load_dotenv()

from database import Base, engine
from routers.todo import router
from routers.external import router as external_router
from routers.llm import router as llm_router
from routers.langchain_chat import router as langchain_router
from routers import rag
from routers import rag_local
from routers import agentic_rag
from routers import travel


@asynccontextmanager
async def lifespan(app: FastAPI):
    Base.metadata.create_all(bind=engine)

    yield

    engine.dispose()


app = FastAPI(lifespan=lifespan)

# 개발용 프런트엔드(frontend/, Vite 기본 포트)에서 부르는 요청만 허용합니다.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)

app.include_router(router) 
app.include_router(external_router)
app.include_router(llm_router)
app.include_router(langchain_router)
app.include_router(rag.router)
app.include_router(rag_local.router)
app.include_router(agentic_rag.router)
app.include_router(travel.router)