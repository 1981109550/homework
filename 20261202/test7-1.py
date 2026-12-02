from langchain.tools import tool
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from pydantic import BaseModel, Field
from langchain_core.messages import ToolMessage, AIMessage, HumanMessage
from langgraph.graph import StateGraph, START, END
from typing import TypedDict

model = ChatOllama(model="qwen3.5:4b", base_url="http://192.168.2.72:11434")

class GetWeatherInput(BaseModel):
    city: str = Field(description="城市名称")

class AddInput(BaseModel):
    a: int = Field(description="第一个数")
    b: int = Field(description="第二个数")

@tool(args_schema=GetWeatherInput)
def get_weather(city) -> str:
    """获取城市天气"""
    return f"The weather in {city} is sunny."

@tool(args_schema=AddInput)
def add(a, b) -> int:
    """相加"""
    return a + b

model_with_tools = model.bind_tools([get_weather, add])

def run_tool(tool_name: str, parameters: dict) -> str:
    if tool_name == "get_weather":
        result = get_weather.invoke(parameters)
        return result
    elif tool_name == "add":
        result = add.invoke(parameters)
        return str(result)
    else:
        return "工具不存在"

chat_prompt = ChatPromptTemplate.from_messages([
    ("system", "你是一个个人助手，你的回答必须很中二，同时语气得很火爆"),
    MessagesPlaceholder(variable_name="history"),
])
chain = chat_prompt | model_with_tools

# 单轮，无reducer，普通list，直接赋值覆盖
class State(TypedDict):
    history: list   # 纯普通list，没有operator.add，节点返回直接整体替换
    input: str

def chatbot(state: State) -> State:
    # 组装消息：原有history + 当前用户输入
    messages = state["history"] + [HumanMessage(content=state["input"])]
    res: AIMessage = chain.invoke({"history": messages})
    # 返回全新列表，直接覆盖state.history
    return {"history": messages + [res]}

def tools(state: State) -> State:
    last_msg = state["history"][-1]
    tool_msgs = []
    for call in last_msg.tool_calls:
        ret = run_tool(call["name"], call["args"])
        tool_msgs.append(ToolMessage(content=ret, tool_call_id=call["id"]))
    # 把工具消息追加到历史，整体返回覆盖
    new_history = state["history"] + tool_msgs
    return {"history": new_history}

def cond_edge1(state: State) -> str:
    last_msg = state["history"][-1]
    if isinstance(last_msg, AIMessage) and last_msg.tool_calls:
        return "tools"
    return END

graph = StateGraph(State)
graph.add_node("chatbot", chatbot)
graph.add_node("tools", tools)

graph.add_edge(START, "chatbot")
graph.add_conditional_edges("chatbot",cond_edge1,{"tools": "tools", END: END})
graph.add_edge("tools", "chatbot")

compiled_graph = graph.compile()

if __name__ == "__main__":
    user_text = input("请输入你的问题：")
    out = compiled_graph.invoke({
        "history": [],
        "input": user_text
    })

    print("\n==== 执行完成 ====")
    for m in out["history"]:
        print(f"[{type(m).__name__}] {m.content}")
