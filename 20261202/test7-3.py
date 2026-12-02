from langchain.tools import tool
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from pydantic import BaseModel, Field
from langchain_core.messages import ToolMessage, AIMessage, HumanMessage
from langgraph.graph import StateGraph, START, END
from typing import TypedDict
from langgraph.checkpoint.memory import InMemorySaver

# ---------------------- 模型与工具定义 ----------------------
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

# ---------------------- Prompt & Chain ----------------------
chat_prompt = ChatPromptTemplate.from_messages([
    ("system",
     "你是一个傲娇可爱的助手。\n"
     "规则：\n"
     "1. 如果信息不足，需要向用户追问，**在回答最前面固定写【ASK_HUMAN】**，后面写你想问的问题；\n"
     "2. 如果可以调用工具，正常输出tool_calls；\n"
     "3. 信息足够，不需要提问、不需要工具，直接输出最终回答。"),
    MessagesPlaceholder(variable_name="history"),
])
chain = chat_prompt | model_with_tools

# ---------------------- State：无reducer ----------------------
class State(TypedDict):
    history: list
    input: str

# ---------------------- 节点定义 ----------------------
def chatbot(state: State) -> State:
    # 重点：取不到history就给[]
    history = state.get("history", [])
    messages = history + [HumanMessage(content=state["input"])]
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
    last_msg = state["history"][-1]
    question = last_msg.content.replace("【ASK_HUMAN】", "").strip()
    user_reply = input(f"\n🤖助手提问：{question}\n👉你的回复：")
    return {"history": state["history"], "input": user_reply}

# ---------------------- 条件路由 ----------------------
def cond_edge1(state: State) -> str:
    last_msg = state["history"][-1]
    if isinstance(last_msg, AIMessage) and last_msg.tool_calls:
        return "tools"
    if last_msg.content.startswith("【ASK_HUMAN】"):
        return "human"
    return END

# ---------------------- 构建图 + 绑定checkpointer记忆 ----------------------
graph = StateGraph(State)
graph.add_node("chatbot", chatbot)
graph.add_node("tools", tools)
graph.add_node("human", human_node)

graph.add_edge(START, "chatbot")
graph.add_conditional_edges(
    "chatbot",
    cond_edge1,
    {
        "tools": "tools",
        "human": "human",
        END: END
    }
)
graph.add_edge("tools", "chatbot")
graph.add_edge("human", "chatbot")

# 内存检查点，实现会话记忆
checkpointer = InMemorySaver()
compiled_graph = graph.compile(checkpointer=checkpointer)

# ---------------------- 多轮交互入口 ----------------------
if __name__ == "__main__":
    # 同一个thread_id = 同一个会话，会记住上下文；更换thread_id开启新对话
    thread_config = {"configurable": {"thread_id": "session_001"}}
    print("===== 多轮对话Agent（支持工具调用+模型主动提问），输入exit退出 =====")
    while True:
        user_text = input("\n👉请输入你的问题：")
        if user_text.strip().lower() == "exit":
            print("会话结束")
            break
        # 重点：不需要每次传入history=[], checkpointer自动读取该thread的历史状态
        out = compiled_graph.invoke(
            {"input": user_text},
            config=thread_config
        )
        # 打印本轮最新AI回答
        last_msg = out["history"][-1]
        if not last_msg.content.startswith("【ASK_HUMAN】"):
            print(f"\n🤖助手：{last_msg.content}")
