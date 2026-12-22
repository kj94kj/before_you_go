"""가상 사용자(페르소나) 질문을 서버에 보내고 채점합니다.

먼저 DB와 서버를 켜 두세요:  docker compose up -d  /  uvicorn main:app
실행:
    python evaluate_personas.py                 # 52문항 전체
    python evaluate_personas.py --only p8,p5    # 페르소나 id에 이 글자가 들어 있는 것만
    python evaluate_personas.py --match 싱가폴,괌  # 질문에 이 단어가 들어 있는 것만 (고친 부분만 다시 볼 때)

질문마다 OpenAI 답변 생성 비용이 듭니다. 채점은 문자열 비교라 비용이 없습니다.
로그(travel_qa_log)에는 input_type="persona"로 남아서 실제 사용자 질문과 구분됩니다.
답변 전문은 data/persona_results.json 에 저장합니다.

통과 기준은 persona_cases.py 맨 위 설명과 같습니다 (나라, 근거, 내용이 모두 맞아야 통과).
"""
import json
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from persona_cases import PERSONAS, keywords_ok

URL = "http://127.0.0.1:8000/travel/chat"
RESULT_FILE = Path("data/persona_results.json")


def ask(question: str) -> dict:
    body = json.dumps({"question": question, "input_type": "persona"}).encode("utf-8")
    request = urllib.request.Request(URL, body, {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            return json.loads(response.read())
    except Exception as error:  # 한 문항이 실패해도 나머지는 계속 채점합니다.
        return {"error": str(error), "answer": "", "answerable": False,
                "citations": [], "sources": [], "search": {}}


def evidence_ok(kind: str, expected: dict, result: dict) -> bool:
    answer = result["answer"]
    cited = [s for s in result["sources"] if s["number"] in result["citations"]]
    if kind == "답변":
        # 인용한 출처 중에 정답 나라의 청크이면서 원문 키워드가 들어 있는 것이 있어야 합니다.
        return all(
            any(
                source["url"].split("/")[4:5] == [slug]
                and any(k.lower() in source["content"].lower() for k in keywords)
                for source in cited
            )
            for slug, keywords in expected.items()
        )
    if kind == "외교부":
        return result["search"].get("source") == "mofa" and all(
            fact in answer for facts in expected.values() for fact in facts
        )
    # 면허표: 표의 문장이 답변에 그대로 있거나, 인용한 출처(면허 표)에 있어야 합니다.
    texts = [answer] + [source["content"] for source in cited]
    return all(
        any(fact in text for text in texts) for facts in expected.values() for fact in facts
    )


def score(kind: str, expected: dict, groups: list, result: dict) -> dict:
    """항목별 O/X. 채점하지 않는 항목은 '-' 입니다."""
    if kind == "자유":
        return {"country": "-", "evidence": "-", "content": "-", "passed": None}
    if kind == "보류":
        return {"country": "-", "evidence": "-", "content": "-", "passed": not result["answerable"]}
    countries = result["search"].get("countries", [])
    country = set(expected) <= set(countries)
    evidence = evidence_ok(kind, expected, result)
    content = keywords_ok(result["answer"], groups)
    return {
        "country": "O" if country else "X",
        "evidence": "O" if evidence else "X",
        "content": "O" if content else "X",
        "passed": bool(result["answerable"] and country and evidence and content),
    }


def main():
    only = sys.argv[sys.argv.index("--only") + 1].split(",") if "--only" in sys.argv else None
    match = sys.argv[sys.argv.index("--match") + 1].split(",") if "--match" in sys.argv else None
    cases = [
        (persona, case)
        for persona in PERSONAS
        if not only or any(word in persona["id"] for word in only)
        for case in persona["questions"]
        if not match or any(word in case[0] for word in match)
    ]
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(lambda item: ask(item[1][0]), cases))

    saved = []
    summary = {}
    current = None
    for (persona, (question, kind, expected, groups)), result in zip(cases, results):
        if persona["id"] != current:
            current = persona["id"]
            print(f"\n[{persona['id']}] {persona['name']}")
            print("결과 | 유형   | 나라 근거 내용 | 답함 | 질문")
        marks = score(kind, expected, groups, result)
        label = "오류" if "error" in result else {True: "통과", False: "탈락", None: "참고"}[marks["passed"]]
        print(
            f"{label} | {kind:<4} |  {marks['country']}    {marks['evidence']}    {marks['content']}  "
            f"|  {'O' if result['answerable'] else 'X'}  | {question}"
        )
        if marks["passed"] is not True:
            first_line = (result.get("error") or result["answer"]).strip().replace("\n", " ")[:150]
            print(f"       → 나라 {result['search'].get('countries', [])} | {first_line}")
        total = summary.setdefault(persona["name"], [0, 0])
        if marks["passed"] is not None:
            total[0] += marks["passed"]
            total[1] += 1
        saved.append({
            "persona": persona["id"], "question": question, "kind": kind, **marks,
            "answerable": result["answerable"], "countries": result["search"].get("countries", []),
            "source": result["search"].get("source"), "answer": result.get("error") or result["answer"],
            "cited_sections": [s["section"] for s in result["sources"] if s["number"] in result["citations"]],
        })

    print("\n페르소나별 통과 (채점하는 문항만)")
    for name, (passed, count) in summary.items():
        print(f"  {passed}/{count} | {name}")
    passed = sum(p for p, _ in summary.values())
    count = sum(c for _, c in summary.values())
    print(f"\n전체 통과 {passed}/{count}")
    # 일부만 돌렸을 때는 전체 결과 파일을 덮어쓰지 않습니다.
    result_file = RESULT_FILE.with_name("persona_results_partial.json") if only or match else RESULT_FILE
    result_file.write_text(json.dumps(saved, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"답변 전문: {result_file}")


if __name__ == "__main__":
    main()
