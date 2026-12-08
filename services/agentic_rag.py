import json

from dotenv import load_dotenv

load_dotenv()

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.graph import MessagesState, StateGraph, START
from langgraph.prebuilt import ToolNode, tools_condition

from services.rag.retrieval import retrieve_documents


@tool
def search_company_policy(query: str) -> str:
    """사내 연차, 재택근무, 복지 규정 문서에서 근거를 검색합니다."""
    documents = retrieve_documents(
        question=query,
        mode="hybrid",
        top_k=4,
    )

    results = [
        {
            "source": document.metadata.get("source", "unknown"),
            "content": document.page_content,
        }
        for document in documents
    ]

    return json.dumps(results, ensure_ascii=False)


tools = [search_company_policy]

model = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0,
)

model_with_tools = model.bind_tools(
    tools,
    parallel_tool_calls=False,
)

SYSTEM_PROMPT = """
당신은 사내 규정 질문에 답하는 도우미입니다.

연차, 재택근무, 복지 등 사내 규정에 관한 질문이면
답하기 전에 search_company_policy 도구로 관련 문서를 검색하세요.

이미 도구의 검색 결과를 받았다면, 다시 검색하지 말고 그 결과를 바탕으로 답하세요.
검색 결과에 근거가 없으면 확인할 수 없다고 말하세요.
답변에 사용한 문서의 source를 함께 알려주세요.

사내 규정과 관계없는 간단한 인사말은 도구 없이 답해도 됩니다.
""".strip()


def agent_node(state: MessagesState) -> dict:
    response = model_with_tools.invoke(
        [
            SystemMessage(content=SYSTEM_PROMPT),
            *state["messages"],
        ]
    )

    return {"messages": [response]}


builder = StateGraph(MessagesState)

builder.add_node("agent", agent_node)
builder.add_node("tools", ToolNode(tools))

builder.add_edge(START, "agent")
builder.add_conditional_edges("agent", tools_condition)
builder.add_edge("tools", "agent")

graph = builder.compile()


def ask_agent(question: str) -> dict:
    result = graph.invoke(
        {"messages": [HumanMessage(content=question)]},
        config={"recursion_limit": 10},
    )

    sources = []
    tool_used = False

    for message in result["messages"]:
        if isinstance(message, ToolMessage):
            if message.name == "search_company_policy":
                tool_used = True

                try:
                    sources.extend(json.loads(message.content))
                except (TypeError, ValueError):
                    pass

    return {
        "answer": result["messages"][-1].content,
        "tool_used": tool_used,
        "sources": sources,
    }