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
    """两个数字相加"""
    return a + b

model_with_tools = model.bind_tools([get_weather, add])

def run_tool(tool_name: str, parameters: dict) -> str:
    if tool_name == "get_weather":
        return get_weather.invoke(parameters)
    elif tool_name == "add":
        return str(add.invoke(parameters))
    else:
        return "未知工具"

chat_prompt = ChatPromptTemplate.from_messages([
    ("system",
     "你是一个傲娇的助手。\n"
     "规则：\n"
     "1. 如果信息不足，需要向用户追问，**在回答最前面固定写【ASK_HUMAN】**，后面写你想问的问题；\n"
     "2. 如果可以调用工具，正常输出tool_calls；\n"
     "3. 信息足够，不需要提问、不需要工具，直接输出最终回答。"),
    MessagesPlaceholder(variable_name="history"),
])
chain = chat_prompt | model_with_tools

# State：无reducer，普通字典
class State(TypedDict):
    history: list
    input: str

def chatbot(state: State) -> State:
    messages = state["history"] + [HumanMessage(content=state["input"])]
    res: AIMessage = chain.invoke({"history": messages})
    new_history = messages + [res]
    return {"history": new_history, "input": ""}

def tools(state: State) -> State:
    last_msg = state["history"][-1]
    tool_msgs = []
    for call in last_msg.tool_calls:
        ret = run_tool(call["name"], call["args"])
        tool_msgs.append(ToolMessage(content=ret, tool_call_id=call["id"]))
    new_history = state["history"] + tool_msgs
    return {"history": new_history, "input": ""}

def human_node(state: State) -> State:
    # 取出模型刚刚的提问消息
    last_msg = state["history"][-1]
    # 去掉标记，展示给用户
    question = last_msg.content.replace("【ASK_HUMAN】", "").strip()
    user_reply = input(f"\n🤖助手提问：{question}\n👉你的回复：")
    # 用户的回复放进input，交给下一轮chatbot
    return {"history": state["history"], "input": user_reply}

# 条件路由：核心，3分支：tools / human / END
def cond_edge1(state: State) -> str:
    last_msg = state["history"][-1]
    # 分支1：有工具调用 → 去tools
    if isinstance(last_msg, AIMessage) and last_msg.tool_calls:
        return "tools"
    # 分支2：包含ASK_HUMAN标记 → 去human节点，找人提问
    if last_msg.content.startswith("【ASK_HUMAN】"):
        return "human"
    # 分支3：结束
    return END

# 构建图，完全匹配你图片结构
graph = StateGraph(State)
graph.add_node("chatbot", chatbot)
graph.add_node("tools", tools)
graph.add_node("human", human_node)

graph.add_edge(START, "chatbot")
graph.add_conditional_edges("chatbot",cond_edge1,
    {
        "tools": "tools",
        "human": "human",
        END: END
    }
)
graph.add_edge("tools", "chatbot")
graph.add_edge("human", "chatbot")

compiled_graph = graph.compile()

if __name__ == "__main__":
    compiled_graph.get_graph().draw_mermaid_png(output_file_path="./20261201/graph72.png")
    user_text = input("请输入你的初始问题：")
    out = compiled_graph.invoke({
        "history": [],
        "input": user_text
    })
    print("\n====对话全部结束，完整消息记录====")
    for m in out["history"]:
        print(f"[{type(m).__name__}] {m.content}")
