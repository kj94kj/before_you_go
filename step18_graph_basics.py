from typing import TypedDict

from langgraph.graph import StateGraph, START, END


class PracticeState(TypedDict):
    question: str
    route: str
    answer: str


def classify_question(state: PracticeState) -> dict:
    question = state["question"]

    if any(word in question for word in ["연차", "재택", "복지"]):
        return {"route": "policy"}

    return {"route": "general"}


def policy_node(state: PracticeState) -> dict:
    return {"answer": f"규정 검색 경로: {state['question']}"}


def general_node(state: PracticeState) -> dict:
    return {"answer": f"일반 답변 경로: {state['question']}"}


builder = StateGraph(PracticeState)

builder.add_node("classify", classify_question)
builder.add_node("policy", policy_node)
builder.add_node("general", general_node)

builder.add_edge(START, "classify")

builder.add_conditional_edges(
    "classify",
    lambda state: state["route"],
    {
        "policy": "policy",
        "general": "general",
    },
)

builder.add_edge("policy", END)
builder.add_edge("general", END)

graph = builder.compile()

for question in ["신입사원 연차는?", "안녕하세요"]:
    result = graph.invoke(
        {
            "question": question,
            "route": "",
            "answer": "",
        }
    )
    print(result)