from typing import TypedDict, Annotated, Sequence
import operator
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage
from langchain_ollama import ChatOllama
from langgraph.graph import StateGraph, START, END
from langgraph.prebuilt import ToolNode
from langgraph.checkpoint.memory import InMemorySaver


# ========== 状态定义 ==========
class State(TypedDict):
    messages: Annotated[Sequence[BaseMessage], operator.add]


# ========== 模拟工具 ==========
def search_info(query: str) -> str:
    """搜索信息工具"""
    return f"【工具结果】查询：{query}，返回模拟内容"


tools = [search_info]
llm = ChatOllama(model="qwen3.5:4b", base_url="http://192.168.2.72:11434").bind_tools(tools)


# 子图：子Agent，自带工具调用闭环
def build_sub_agent_graph():
    def sub_chatbot(state: State):
        resp = llm.invoke(state["messages"])
        return {"messages": [resp]}

    def sub_should_continue(state: State):
        last_msg = state["messages"][-1]
        if last_msg.additional_kwargs.get("tool_calls"):
            return "tools"
        return END

    sub_builder = StateGraph(State)
    sub_builder.add_node("sub_chatbot", sub_chatbot)
    sub_builder.add_node("tools", ToolNode(tools))

    sub_builder.add_edge(START, "sub_chatbot")
    sub_builder.add_conditional_edges(
        "sub_chatbot",
        sub_should_continue,
        {"tools": "tools", END: END}
    )
    sub_builder.add_edge("tools", "sub_chatbot")
    return sub_builder.compile()


sub_agent = build_sub_agent_graph()


# ========== 主图节点 ==========
def master_router(state: State):
    """主节点：交给子Agent处理"""
    return sub_agent.invoke(state)


# def human_node(state: State):
#     # 在这里阻塞等待用户输入；实际交互框架可以替换成前端回调
#     user_input = input("\n【模型向你提问，请回复】> ")
#     return {"messages": [HumanMessage(content=user_input)]}
def human_node(state: State):
    # 取出模型刚刚发出的提问消息并打印给用户
    last_msg = state["messages"][-1]
    if isinstance(last_msg, AIMessage):
        print(f"\n模型提问：{last_msg.content}")

    user_input = input("请回复> ")
    return {"messages": [HumanMessage(content=user_input)]}



def decide_flow(state: State):
    """简单分支：如果模型想追问用户，走 human；否则结束本轮"""
    last = state["messages"][-1]
    # 你可以自己定义判断规则，这里示例：AIMessage 内容带【询问】就跳转人工
    if isinstance(last, AIMessage) and "【询问】" in last.content:
        return "human"
    return END


# 主图组装
master_builder = StateGraph(State)
master_builder.add_node("sub_agent_run", master_router)
master_builder.add_node("human", human_node)

master_builder.add_edge(START, "sub_agent_run")
master_builder.add_conditional_edges(
    "sub_agent_run",
    decide_flow,
    ["human", END]
)
master_builder.add_edge("human", "sub_agent_run")

checkpointer = InMemorySaver()
graph = master_builder.compile(checkpointer=checkpointer)
# graph.get_graph().draw_mermaid_png(output_file_path="./20261203/graph.png")


# ========== 运行入口 ==========
if __name__ == "__main__":
    thread_config = {"configurable": {"thread_id": "001"}}
    while True:
        user_text = input("你：")
        if user_text in ["exit", "quit"]:
            break
        result = graph.invoke(
            {"messages": [HumanMessage(content=user_text)]},
            config=thread_config
        )
        # 流程全部结束后打印最后一条AI消息
        last = result["messages"][-1]
        if isinstance(last, AIMessage):
            print(f"AI：{last.content}")


