# 基于 test2.py 的聊天服务：FastAPI 后端 + 一个简洁的聊天页面
#
# 启动：python 20261127/app.py
# 浏览器打开：http://127.0.0.1:8000

import os

import uvicorn
from fastapi import FastAPI
from fastapi.responses import HTMLResponse, StreamingResponse
from pydantic import BaseModel, Field

from langchain.messages import AIMessage, HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

SYSTEM_PROMPT = (
    "你是一个聊天助手，你的语言风格很幽默，"
    "可以参考郭德纲的语言风格，可以适当使用网络流行语"
)

# 和 test2.py 一致；地址、模型名可以通过环境变量覆盖
model = ChatOpenAI(
    model=os.getenv("MODEL_NAME", "qwen3.5:4b"),
    api_key=os.getenv("MODEL_API_KEY", "123"),
    base_url=os.getenv("MODEL_BASE_URL", "http://127.0.0.1:11434/v1"),
    temperature=0.8
)

app = FastAPI(title="极简聊天")

# 最多把最近多少条历史消息一起发给模型，防止上下文越聊越长
MAX_HISTORY = 20


class Message(BaseModel):
    role: str  # "user" | "assistant"
    content: str


class ChatRequest(BaseModel):
    message: str
    history: list[Message] = Field(default_factory=list)


def build_messages(req: ChatRequest) -> list:
    """把前端传来的历史 + 本次输入，组装成 langchain 的消息列表。"""
    messages = [SystemMessage(content=SYSTEM_PROMPT)]
    for item in req.history[-MAX_HISTORY:]:
        cls = HumanMessage if item.role == "user" else AIMessage
        messages.append(cls(content=item.content))
    messages.append(HumanMessage(content=req.message))
    return messages


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return PAGE


@app.post("/api/chat")
async def chat(req: ChatRequest) -> StreamingResponse:
    messages = build_messages(req)

    async def stream():
        try:
            async for chunk in model.astream(messages):
                if isinstance(chunk.content, str) and chunk.content:
                    yield chunk.content
        except Exception as exc:  # 模型服务连不上时，把错误直接显示在气泡里
            yield f"\n\n[请求失败] {type(exc).__name__}: {exc}"

    return StreamingResponse(stream(), media_type="text/plain; charset=utf-8")


PAGE = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>极简聊天</title>
<style>
  :root {
    --bg: #f5f6f8; --card: #fff; --line: #e4e6eb;
    --text: #1f2329; --muted: #8a9099; --brand: #2f6fed;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; height: 100vh; display: flex; flex-direction: column;
    font: 15px/1.6 -apple-system, "Segoe UI", "Microsoft YaHei", sans-serif;
    background: var(--bg); color: var(--text);
  }
  header {
    display: flex; align-items: center; justify-content: space-between;
    padding: 14px 20px; background: var(--card); border-bottom: 1px solid var(--line);
  }
  header h1 { margin: 0; font-size: 16px; font-weight: 600; }
  #clear {
    padding: 6px 12px; font-size: 13px; cursor: pointer;
    border: 1px solid var(--line); border-radius: 8px;
    background: transparent; color: var(--muted);
  }
  #clear:hover { color: var(--text); border-color: #c9cdd4; }
  #list {
    flex: 1; overflow-y: auto; padding: 20px;
    display: flex; flex-direction: column; gap: 14px;
  }
  .row { display: flex; }
  .row.user { justify-content: flex-end; }
  .bubble {
    max-width: 72%; padding: 10px 14px; border-radius: 14px;
    white-space: pre-wrap; word-break: break-word;
  }
  .user .bubble { background: var(--brand); color: #fff; border-bottom-right-radius: 4px; }
  .ai .bubble { background: var(--card); border: 1px solid var(--line); border-bottom-left-radius: 4px; }
  .hint { margin-top: 40px; text-align: center; font-size: 12px; color: var(--muted); }
  footer {
    display: flex; gap: 10px; padding: 12px 20px 18px;
    background: var(--card); border-top: 1px solid var(--line);
  }
  #input {
    flex: 1; height: 44px; max-height: 140px; padding: 11px 14px; resize: none;
    font: inherit; border: 1px solid var(--line); border-radius: 10px; outline: none;
  }
  #input:focus { border-color: var(--brand); }
  #send {
    padding: 0 22px; font-size: 15px; cursor: pointer;
    border: 0; border-radius: 10px; background: var(--brand); color: #fff;
  }
  #send:disabled { opacity: .5; cursor: not-allowed; }
</style>
</head>
<body>
<header>
  <h1>极简聊天</h1>
  <button id="clear">清空对话</button>
</header>
<div id="list"><div class="hint">输入内容开始聊天，Enter 发送 / Shift+Enter 换行</div></div>
<footer>
  <textarea id="input" placeholder="说点什么…" autofocus></textarea>
  <button id="send">发送</button>
</footer>
<script>
const list = document.getElementById('list');
const input = document.getElementById('input');
const sendBtn = document.getElementById('send');
const history = [];          // [{role: 'user' | 'assistant', content: string}]
const EMPTY_HINT = '<div class="hint">输入内容开始聊天，Enter 发送 / Shift+Enter 换行</div>';
let busy = false;

function addRow(role, text) {
  const row = document.createElement('div');
  row.className = 'row ' + (role === 'user' ? 'user' : 'ai');
  const bubble = document.createElement('div');
  bubble.className = 'bubble';
  bubble.textContent = text;
  row.appendChild(bubble);
  list.appendChild(row);
  list.scrollTop = list.scrollHeight;
  return bubble;
}

async function send() {
  const text = input.value.trim();
  if (!text || busy) return;

  busy = true;
  sendBtn.disabled = true;
  const hint = list.querySelector('.hint');
  if (hint) hint.remove();

  input.value = '';
  addRow('user', text);
  const bubble = addRow('assistant', '正在思考…');

  try {
    const res = await fetch('/api/chat', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ message: text, history }),
    });
    if (!res.ok) throw new Error('HTTP ' + res.status);

    // 后端是流式返回的纯文本，边收边显示
    const reader = res.body.getReader();
    const decoder = new TextDecoder('utf-8');
    let reply = '';
    bubble.textContent = '';
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      reply += decoder.decode(value, { stream: true });
      bubble.textContent = reply;
      list.scrollTop = list.scrollHeight;
    }

    if (reply.trim()) {
      history.push({ role: 'user', content: text });
      history.push({ role: 'assistant', content: reply.trim() });
    }
  } catch (err) {
    bubble.textContent = '出错了：' + err.message;
  } finally {
    busy = false;
    sendBtn.disabled = false;
    input.focus();
  }
}

sendBtn.onclick = send;
input.addEventListener('keydown', function (e) {
  if (e.key === 'Enter' && !e.shiftKey) {
    e.preventDefault();
    send();
  }
});
document.getElementById('clear').onclick = function () {
  history.length = 0;
  list.innerHTML = EMPTY_HINT;
  input.focus();
};
</script>
</body>
</html>
"""


if __name__ == "__main__":
    # 想用手机/局域网访问就把 host 改成 "0.0.0.0"
    uvicorn.run(app, host="127.0.0.1", port=8000)
