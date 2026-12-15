"""질문·답변 로그(travel_qa_log)와 👍/👎 저장. LLM은 부르지 않습니다."""
import logging

from database import SessionLocal
from models.travel_qa_log import TravelQaLog


logger = logging.getLogger(__name__)


class Record:
    """스트림 이벤트를 지켜보면서 로그에 남길 내용을 모읍니다."""

    def __init__(self, question: str, input_type: str):
        self.question = question
        self.input_type = input_type
        self.answer = ""
        self.countries = []
        self.source = None
        self.sources = []
        self.citations = []

    def add(self, event: str, data):
        if event == "search":
            self.countries = data.get("countries", [])
            self.source = data.get("source")
        elif event == "sources":
            self.sources = data
        elif event == "delta":
            self.answer += data["content"]
        elif event in ("abstain", "clarify"):
            # 화면처럼, 이미 보낸 글이 있어도 안내 문구로 바꿉니다.
            self.answer = data["message"]
        elif event == "done":
            self.citations = data["citations"]

    def save(self, outcome: str) -> str | None:
        """저장한 로그의 id. 로그 때문에 답변이 실패하면 안 되므로, 저장하지 못하면 None을 돌려줍니다."""
        try:
            with SessionLocal() as db:
                log = TravelQaLog(
                    question=self.question,
                    answer=self.answer,
                    countries=self.countries,
                    source=self.source,
                    sources=[
                        {
                            "number": source["number"],
                            "country": source["country"],
                            "section": source["section"],
                            "url": source["url"],
                            "cited": source["number"] in self.citations,
                        }
                        for source in self.sources
                    ],
                    outcome=outcome,
                    input_type=self.input_type,
                )
                db.add(log)
                db.commit()
                return str(log.id)
        except Exception:
            logger.exception("travel qa log save failed")
            return None


def record_result(question: str, input_type: str, result: dict) -> str | None:
    """스트리밍이 아닌 /travel/chat 의 결과를 저장합니다."""
    search = result.get("search", {})
    record = Record(question, input_type)
    record.answer = result["answer"]
    record.countries = search.get("countries", [])
    record.source = search.get("source")
    record.sources = result.get("sources", [])
    record.citations = result.get("citations", [])
    if result["answerable"]:
        outcome = "answer"
    else:
        outcome = "clarify" if search.get("outcome") == "clarify" else "abstain"
    return record.save(outcome)


def save_feedback(log_id, rating: str, reason: str | None, comment: str | None) -> bool:
    """해당 로그에 평가를 저장합니다. 다시 누르면 마지막 평가로 바뀝니다. 없는 로그면 False."""
    with SessionLocal() as db:
        log = db.get(TravelQaLog, log_id)
        if log is None:
            return False
        log.rating = rating
        # 이유는 👎에만 남깁니다.
        log.reason = reason if rating == "down" else None
        log.comment = ((comment or "").strip() or None) if rating == "down" else None
        db.commit()
        return True
