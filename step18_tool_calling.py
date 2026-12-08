from dotenv import load_dotenv
from langchain_core.messages import HumanMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI

load_dotenv()


@tool
def multiply(a: int, b: int) -> int:
    """두 정수를 곱합니다."""
    return a * b


model = ChatOpenAI(model="gpt-4o-mini", temperature=0)

# 이 단계에서는 모델이 반드시 도구 호출을 요청하게 합니다.
model_with_tools = model.bind_tools(
    [multiply],
    tool_choice="required",
)

messages = [HumanMessage(content="12와 7을 곱해줘.")]

# 1. LLM이 도구 이름과 인자를 제안합니다.
first_response = model_with_tools.invoke(messages)
messages.append(first_response)

print("LLM의 도구 호출 요청:", first_response.tool_calls)

# 2. Python이 실제 함수를 실행합니다.
for tool_call in first_response.tool_calls:
    tool_result = multiply.invoke(tool_call)
    messages.append(tool_result)
    print("도구 실행 결과:", tool_result.content)

# 3. 도구 결과를 LLM에 돌려주어 최종 답변을 받습니다.
final_response = model.invoke(messages)
print("최종 답변:", final_response.content)