import asyncio
import json
import logging

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import StreamingResponse

from schemas.travel import FeedbackRequest, TravelRequest, VisitorRequest
from services.travel import generation, guide, limits, qa_log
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


# LLM을 부르는 주소에는 질문 수 제한과 하루 비용 상한을 겁니다 (services/travel/limits.py).
LIMITED = [Depends(limits.guard)]


@router.post("/visitor")
def visitor(request: Request, body: VisitorRequest | None = None):
    """로그인 대신 쓰는 브라우저 ID. 화면이 저장해 두고 질문마다 X-Visitor-Id 헤더로 보냅니다."""
    token = limits.issue_visitor(request, body.turnstile_token if body else None)
    return {"visitor_id": token}


@router.post("/search", dependencies=LIMITED)
async def search(request: TravelRequest):
    plan = await make_plan(request.question)
    slugs = [request.country] if request.country else resolve_country_slugs(plan.countries)
    documents = retrieve(plan.query, slugs, request.mode, request.top_k)
    return {
        "countries": slugs,
        "english_query": plan.query,
        "documents": generation.make_sources(documents),
    }


@router.post("/chat", dependencies=LIMITED)
async def chat(request: TravelRequest):
    result = await generation.ask(
        request.question,
        request.history,
        request.country,
        request.mode,
        request.top_k,
    )
    log_id = await asyncio.to_thread(
        qa_log.record_result, request.question, request.input_type, result
    )
    return {**result, "log_id": log_id} if log_id else result


@router.post("/feedback", status_code=204)
def feedback(request: FeedbackRequest):
    """답변 아래 👍/👎. log_id 는 done 이벤트(또는 /travel/chat 응답)에서 받은 값입니다."""
    if not qa_log.save_feedback(request.log_id, request.rating, request.reason, request.comment):
        raise HTTPException(status_code=404, detail="Log not found")


# 첫 이벤트가 나오기까지, 그리고 이벤트 사이에 기다리는 최대 시간(초)입니다.
STREAM_TIMEOUT = 45
TIMEOUT_MESSAGE = "응답이 너무 오래 걸려 중단했습니다. 잠시 뒤 다시 시도해 주세요."
ERROR_MESSAGE = "답변을 만드는 중 문제가 생겼습니다. 잠시 뒤 다시 시도해 주세요."


def sse(event: str, data) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


@router.post("/chat/stream", dependencies=LIMITED)
async def chat_stream(request: TravelRequest):
    """이벤트 종류: search, sources, delta, abstain, clarify, done, error.

    정상 흐름은 항상 done으로 끝나고, 실패하면 error로 끝납니다.
    어느 쪽이든 질문과 답변을 travel_qa_log에 저장하고, done에는 👍/👎를 남길 때 쓸 log_id를 붙입니다.
    """
    record = qa_log.Record(request.question, request.input_type)

    async def event_generator():
        items = generation.stream(
            request.question,
            request.history,
            request.country,
            request.mode,
            request.top_k,
        )
        finished = False
        try:
            while True:
                try:
                    item = await asyncio.wait_for(anext(items), STREAM_TIMEOUT)
                except StopAsyncIteration:
                    break
                record.add(item["event"], item["data"])
                if item["event"] == "done":
                    finished = True
                    log_id = await asyncio.to_thread(record.save, item["data"]["outcome"])
                    if log_id:
                        item["data"]["log_id"] = log_id
                yield sse(item["event"], item["data"])
        except asyncio.TimeoutError:
            finished = True
            await asyncio.to_thread(record.save, "error")
            yield sse("error", {"message": TIMEOUT_MESSAGE, "kind": "timeout"})
        except Exception:
            # 내부 오류 내용(키, 주소 등)은 화면으로 보내지 않고 서버 로그에만 남깁니다.
            logger.exception("travel chat stream failed")
            finished = True
            await asyncio.to_thread(record.save, "error")
            yield sse("error", {"message": ERROR_MESSAGE, "kind": "server"})
        finally:
            if not finished:
                # 사용자가 "중지"를 눌러 연결이 끊긴 경우. 이미 취소된 요청이라 기다리지 않고 맡겨 둡니다.
                asyncio.get_running_loop().run_in_executor(None, record.save, "stopped")
            await items.aclose()

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
