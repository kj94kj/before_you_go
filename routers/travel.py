import json

from fastapi import APIRouter
from fastapi.responses import StreamingResponse

from schemas.travel import TravelRequest
from services.travel import generation
from services.travel.parse import load_countries
from services.travel.retrieval import make_plan, resolve_country_slugs, retrieve


router = APIRouter(prefix="/travel", tags=["Travel advice RAG"])


@router.get("/countries")
def countries():
    return [
        {"slug": slug, "title": title}
        for slug, title in load_countries().items()
    ]


@router.post("/search")
async def search(request: TravelRequest):
    plan = await make_plan(request.question)
    slugs = [request.country] if request.country else resolve_country_slugs(plan.countries)
    documents = retrieve(plan.english_query, slugs, request.mode, request.top_k)
    return {
        "countries": slugs,
        "english_query": plan.english_query,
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


@router.post("/chat/stream")
async def chat_stream(request: TravelRequest):
    async def event_generator():
        async for item in generation.stream(
            request.question,
            request.history,
            request.country,
            request.mode,
            request.top_k,
        ):
            data = json.dumps(item["data"], ensure_ascii=False)
            yield f"event: {item['event']}\ndata: {data}\n\n"

        yield "event: done\ndata: {}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
