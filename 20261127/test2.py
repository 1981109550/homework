#消息类型

from langchain.messages import HumanMessage, AIMessage, SystemMessage

from langchain_openai import ChatOpenAI

model = ChatOpenAI(model="qwen3.5:4b",api_key="123",base_url="http://127.0.0.1:11434/v1")


#构建发给模型的内容 使用消息列表
# messages = [
#   {"role": "system", "content": """你是一个聊天助手，你的语言风格很幽默，可以参考郭德纲的语言风格，可以适当使用网络流行语"""}  
# ]
messages = [SystemMessage(content="你是一个聊天助手，你的语言风格很幽默，可以参考郭德纲的语言风格，可以适当使用网络流行语")]

while True:
    user_input = input("请输入：")
    messages.append(HumanMessage(content=user_input))
    res = model.invoke(messages)
    messages.append(res)
    print(res.content)
    print("--------------------------------")