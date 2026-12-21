"""실사용 로그에서 평가셋에 넣을 만한 질문을 뽑아 travel_eval_cases.py 형식으로 출력합니다.

뽑는 것: 👎를 받은 질문 전부 + 보류된 질문 중 직접 입력한 것.

python review_feedback.py

DB만 읽습니다(LLM 호출 없음, 파일 수정 없음). 정답 키워드는 문서를 보고 사람이 정해야 하므로 비워 둡니다.
쓸 만한 줄만 골라 키워드를 채운 뒤 travel_eval_cases.py 의 GOLD_CASES 에 붙여 넣으세요.
"""
import json
import sys

from dotenv import load_dotenv

load_dotenv()

from sqlalchemy import and_, or_, select

from database import SessionLocal
from models.travel_qa_log import TravelQaLog
from services.travel.country_names import named_in
from travel_eval_cases import ABSTAIN_CASES, GOLD_CASES, MOFA_CASES

REASONS = {"wrong": "틀림", "no_answer": "답 안 함", "incomplete": "부족함"}
INPUT_TYPES = {"typed": "직접 입력", "suggested": "추천 질문", "persona": "가상 사용자"}
OUTCOMES = {"answer": "답함", "abstain": "보류", "clarify": "나라 되묻기"}


def load_logs() -> list[TravelQaLog]:
    query = (
        select(TravelQaLog)
        .where(or_(
            TravelQaLog.rating == "down",
            and_(TravelQaLog.outcome == "abstain", TravelQaLog.input_type == "typed"),
        ))
        .order_by(TravelQaLog.created_at.desc())
    )
    with SessionLocal() as db:
        return list(db.scalars(query))


def one_line(text: str, limit: int = 200) -> str:
    """주석 한 줄에 들어가게 줄바꿈을 없애고 자릅니다."""
    text = " ".join(text.split())
    return text if len(text) <= limit else text[:limit] + "…"


def format_case(logs: list[TravelQaLog], known: set[str]) -> str:
    """같은 질문의 로그들(최신순)을 평가셋 항목 하나로 만듭니다. 설명은 주석으로 붙입니다."""
    # 👎가 있으면 그 로그를, 없으면 가장 최근 로그를 보여 줍니다.
    log = next((log for log in logs if log.rating == "down"), logs[0])

    labels = [f"{log.created_at.astimezone():%Y-%m-%d}", INPUT_TYPES[log.input_type], OUTCOMES[log.outcome]]
    if log.rating == "down":
        labels.append("👎" + (f" {REASONS[log.reason]}" if log.reason else ""))
    if len(logs) > 1:
        labels.append(f"{len(logs)}번")
    lines = [" · ".join(labels)]

    if log.comment:
        lines.append(f"의견: {one_line(log.comment)}")
    lines.append(f"답변: {one_line(log.answer)}")
    for source in log.sources:
        if source["cited"]:
            lines.append(f"인용: {one_line(source['section'])} {source['url']}")

    if log.question in known:
        lines.append("참고: 이미 평가셋에 있는 질문입니다.")
    if log.source == "mofa":
        lines.append("참고: 외교부 데이터로 답한 질문입니다. MOFA_CASES 형식으로 바꿔 넣으세요.")
    if any(not named_in(log.question, slug) for slug in log.countries):
        lines.append("참고: 나라를 앞 대화에서 이어받은 질문입니다. 질문에 나라 이름을 넣거나 FOLLOWUP_CASES에 넣으세요.")
    if log.outcome == "abstain":
        lines.append("참고: 문서에 정말 없는 내용이면 보류가 정답이므로 ABSTAIN_CASES에 넣으세요.")

    expected = {slug: [] for slug in log.countries} or {"나라 slug": []}
    case = f"({json.dumps(log.question, ensure_ascii=False)}, {json.dumps(expected, ensure_ascii=False)}),"
    return "\n".join([f"    # {line}" for line in lines] + [f"    {case}"])


def main():
    sys.stdout.reconfigure(encoding="utf-8")

    groups: dict[str, list[TravelQaLog]] = {}
    for log in load_logs():
        groups.setdefault(log.question.strip(), []).append(log)

    if not groups:
        print("👎를 받았거나 보류된 직접 입력 질문이 없습니다.")
        return

    known = {case[0] for case in GOLD_CASES + MOFA_CASES + ABSTAIN_CASES}
    print(f"# 👎 또는 보류된 직접 입력 질문 {len(groups)}개. 빈 목록 []에 정답 키워드를 채워 넣으세요.\n")
    print("\n\n".join(format_case(logs, known) for logs in groups.values()))


if __name__ == "__main__":
    main()
