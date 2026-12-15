import asyncio
import json
import logging

from fastapi import APIRouter
from fastapi.responses import StreamingResponse

from schemas.travel import TravelRequest
from services.travel import generation, guide
from services.travel.parse import load_countries
from services.travel.retrieval import make_plan, resolve_country_slugs, retrieve


logger = logging.getLogger(__name__)

router = APIRouter(prefix="/travel", tags=["Travel advice RAG"])


@router.get("/countries")
def countries():
    return [
        {"slug": slug, "title": title}
        for slug, title in load_countries().items()
    ]


@router.get("/guide")
def guide_topics():
    """화면의 추천 질문 가이드. 질문 문구의 {country} 자리에 나라 이름을 넣어 보냅니다."""
    return {"topics": guide.TOPICS, "countries": guide.COUNTRIES}


@router.post("/search")
async def search(request: TravelRequest):
    plan = await make_plan(request.question)
    slugs = [request.country] if request.country else resolve_country_slugs(plan.countries)
    documents = retrieve(plan.query, slugs, request.mode, request.top_k)
    return {
        "countries": slugs,
        "english_query": plan.query,
        "documents": generation.make_sources(documents),
    }


@router.post("/chat")
async def chat(request: TravelRequest):
    return await generation.ask(
        request.question,
        request.history,
        request.country,
        request.mode,
        request.top_k,
    )


# 첫 이벤트가 나오기까지, 그리고 이벤트 사이에 기다리는 최대 시간(초)입니다.
STREAM_TIMEOUT = 45
TIMEOUT_MESSAGE = "응답이 너무 오래 걸려 중단했습니다. 잠시 뒤 다시 시도해 주세요."
ERROR_MESSAGE = "답변을 만드는 중 문제가 생겼습니다. 잠시 뒤 다시 시도해 주세요."


def sse(event: str, data) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


@router.post("/chat/stream")
async def chat_stream(request: TravelRequest):
    """이벤트 종류: search, sources, delta, abstain, clarify, done, error.

    정상 흐름은 항상 done으로 끝나고, 실패하면 error로 끝납니다.
    """
    async def event_generator():
        items = generation.stream(
            request.question,
            request.history,
            request.country,
            request.mode,
            request.top_k,
        )
        try:
            while True:
                try:
                    item = await asyncio.wait_for(anext(items), STREAM_TIMEOUT)
                except StopAsyncIteration:
                    break
                yield sse(item["event"], item["data"])
        except asyncio.TimeoutError:
            yield sse("error", {"message": TIMEOUT_MESSAGE, "kind": "timeout"})
        except Exception:
            # 내부 오류 내용(키, 주소 등)은 화면으로 보내지 않고 서버 로그에만 남깁니다.
            logger.exception("travel chat stream failed")
            yield sse("error", {"message": ERROR_MESSAGE, "kind": "server"})
        finally:
            await items.aclose()

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
