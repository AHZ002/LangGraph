from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
from typing import List
import json
import uuid
import asyncio
import sqlite3

from langgraph.graph import StateGraph, START, END
from typing import TypedDict, Annotated
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, ToolMessage
from langchain_groq import ChatGroq
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_core.tools import tool
from dotenv import load_dotenv
import requests

load_dotenv()

app = FastAPI()

# -------------------
# LLM Setup
# -------------------
llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    temperature=0
)

# -------------------
# Tools Setup
# -------------------
search_tool = DuckDuckGoSearchRun(region="us-en")

@tool
def get_stock_price(symbol: str) -> dict:
    """
    Fetch latest stock price for a given symbol (e.g. 'AAPL', 'TSLA') 
    using Alpha Vantage with API key in the URL.
    """
    url = f"https://www.alphavantage.co/query?function=GLOBAL_QUOTE&symbol={symbol}&apikey=C9PE94QUEW9VWGFM"
    r = requests.get(url)
    return r.json()

tools = [search_tool, get_stock_price]
llm_with_tools = llm.bind_tools(tools)

# -------------------
# State
# -------------------
class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]

# -------------------
# Nodes
# -------------------
def chat_node(state: ChatState):
    """LLM node that may answer or request a tool call."""
    messages = state["messages"]
    response = llm_with_tools.invoke(messages)
    return {"messages": [response]}

# -------------------
# Initialize Graph with Sync Checkpointer
# -------------------
import sqlite3

# Create checkpointer directly with connection
conn = sqlite3.connect("chatbot.db", check_same_thread=False)
checkpointer = SqliteSaver(conn)

tool_node = ToolNode(tools)

graph = StateGraph(ChatState)
graph.add_node("chat_node", chat_node)
graph.add_edge(START, "chat_node")
graph.add_node("tools", tool_node)
graph.add_conditional_edges("chat_node", tools_condition)
graph.add_edge("tools", "chat_node")

chatbot = graph.compile(checkpointer=checkpointer)

# -------------------
# API Models
# -------------------
class MessageRequest(BaseModel):
    content: str
    thread_id: str

class ThreadResponse(BaseModel):
    threads: List[str]

class ConversationResponse(BaseModel):
    messages: List[dict]

# -------------------
# REST Endpoints
# -------------------
@app.get("/api/threads", response_model=ThreadResponse)
def get_threads():
    """Get all thread IDs"""
    all_threads = set()
    for checkpoint in checkpointer.list(None):
        all_threads.add(checkpoint.config["configurable"]["thread_id"])
    return ThreadResponse(threads=list(all_threads))

@app.get("/api/conversation/{thread_id}", response_model=ConversationResponse)
def get_conversation(thread_id: str):
    """Get conversation history for a thread"""
    state = chatbot.get_state(config={"configurable": {"thread_id": thread_id}})
    messages = state.values.get("messages", [])
    
    formatted_messages = []
    for msg in messages:
        if isinstance(msg, HumanMessage):
            formatted_messages.append({"role": "user", "content": msg.content})
        elif isinstance(msg, AIMessage):
            formatted_messages.append({"role": "assistant", "content": msg.content})
    
    return ConversationResponse(messages=formatted_messages)

# -------------------
# WebSocket for Streaming
# -------------------
@app.websocket("/ws/{thread_id}")
async def websocket_endpoint(websocket: WebSocket, thread_id: str):
    await websocket.accept()
    
    try:
        while True:
            # Receive message from client
            data = await websocket.receive_text()
            message_data = json.loads(data)
            user_message = message_data.get("content", "")
            
            config = {
                "configurable": {"thread_id": thread_id},
                "metadata": {"thread_id": thread_id},
                "run_name": "chat_turn",
            }
            
            # Send acknowledgment
            await websocket.send_json({
                "type": "user_message",
                "content": user_message
            })
            
            # Stream response
            full_response = ""
            current_tool = None
            
            def sync_stream():
                nonlocal full_response, current_tool
                results = []
                
                for message_chunk, metadata in chatbot.stream(
                    {"messages": [HumanMessage(content=user_message)]},
                    config=config,
                    stream_mode="messages",
                ):
                    # Handle tool messages
                    if isinstance(message_chunk, ToolMessage):
                        tool_name = getattr(message_chunk, "name", "tool")
                        if current_tool != tool_name:
                            current_tool = tool_name
                            results.append(("tool_start", tool_name))
                    
                    # Stream AI messages
                    if isinstance(message_chunk, AIMessage) and message_chunk.content:
                        chunk_content = message_chunk.content
                        full_response += chunk_content
                        results.append(("content", chunk_content))
                
                return results, current_tool
            
            # Run sync function in executor
            loop = asyncio.get_event_loop()
            results, final_tool = await loop.run_in_executor(None, sync_stream)
            
            # Send all results
            for result_type, result_data in results:
                if result_type == "tool_start":
                    await websocket.send_json({
                        "type": "tool_start",
                        "tool": result_data
                    })
                elif result_type == "content":
                    await websocket.send_json({
                        "type": "content",
                        "content": result_data
                    })
            
            # Send completion signals
            if final_tool:
                await websocket.send_json({
                    "type": "tool_end",
                    "tool": final_tool
                })
            
            await websocket.send_json({
                "type": "done",
                "full_content": full_response
            })
            
    except WebSocketDisconnect:
        print(f"Client disconnected from thread {thread_id}")
    except Exception as e:
        print(f"Error in websocket: {e}")
        await websocket.send_json({
            "type": "error",
            "message": str(e)
        })

# -------------------
# Frontend HTML
# -------------------
@app.get("/")
async def get_frontend():
    html_content = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>LangGraph MCP Chatbot</title>
    <style>
        * {
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }
        
        body {
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Oxygen, Ubuntu, Cantarell, sans-serif;
            display: flex;
            height: 100vh;
            background: #f5f5f5;
        }
        
        .sidebar {
            width: 280px;
            background: #1a1a1a;
            color: white;
            padding: 20px;
            overflow-y: auto;
            border-right: 1px solid #333;
        }
        
        .sidebar h1 {
            font-size: 18px;
            margin-bottom: 20px;
            color: #fff;
            font-weight: 600;
        }
        
        .new-chat-btn {
            width: 100%;
            padding: 12px;
            background: #10a37f;
            color: white;
            border: none;
            border-radius: 6px;
            cursor: pointer;
            font-size: 14px;
            font-weight: 500;
            margin-bottom: 20px;
            transition: background 0.2s;
        }
        
        .new-chat-btn:hover {
            background: #0e8c6d;
        }
        
        .conversations h2 {
            font-size: 12px;
            color: #8e8ea0;
            margin-bottom: 10px;
            text-transform: uppercase;
            font-weight: 600;
        }
        
        .thread-item {
            padding: 10px 12px;
            background: #2a2a2a;
            margin-bottom: 6px;
            border-radius: 6px;
            cursor: pointer;
            font-size: 13px;
            transition: background 0.2s;
            word-break: break-all;
            color: #e3e3e3;
        }
        
        .thread-item:hover {
            background: #3a3a3a;
        }
        
        .thread-item.active {
            background: #10a37f;
            color: white;
        }
        
        .main-content {
            flex: 1;
            display: flex;
            flex-direction: column;
            background: white;
        }
        
        .chat-container {
            flex: 1;
            overflow-y: auto;
            padding: 20px;
            background: #ffffff;
        }
        
        .message {
            margin-bottom: 20px;
            display: flex;
            flex-direction: column;
        }
        
        .message.user {
            align-items: flex-end;
        }
        
        .message.assistant {
            align-items: flex-start;
        }
        
        .message-content {
            max-width: 70%;
            padding: 12px 16px;
            border-radius: 12px;
            white-space: pre-wrap;
            word-wrap: break-word;
            line-height: 1.5;
        }
        
        .message.user .message-content {
            background: #10a37f;
            color: white;
        }
        
        .message.assistant .message-content {
            background: #f7f7f8;
            color: #1a1a1a;
            border: 1px solid #e5e5e5;
        }
        
        .tool-status {
            padding: 8px 12px;
            background: #fef3c7;
            color: #92400e;
            border-radius: 6px;
            font-size: 13px;
            margin-bottom: 8px;
            max-width: 70%;
            border: 1px solid #fde68a;
        }
        
        .input-area {
            padding: 20px;
            border-top: 1px solid #e5e5e5;
            background: #ffffff;
        }
        
        .input-container {
            display: flex;
            gap: 12px;
            max-width: 900px;
            margin: 0 auto;
        }
        
        #messageInput {
            flex: 1;
            padding: 12px 16px;
            border: 1px solid #d1d5db;
            border-radius: 8px;
            font-size: 14px;
            resize: none;
            font-family: inherit;
            line-height: 1.5;
        }
        
        #messageInput:focus {
            outline: none;
            border-color: #10a37f;
            box-shadow: 0 0 0 3px rgba(16, 163, 127, 0.1);
        }
        
        #sendBtn {
            padding: 12px 24px;
            background: #10a37f;
            color: white;
            border: none;
            border-radius: 8px;
            cursor: pointer;
            font-size: 14px;
            font-weight: 500;
            transition: background 0.2s;
        }
        
        #sendBtn:hover:not(:disabled) {
            background: #0e8c6d;
        }
        
        #sendBtn:disabled {
            background: #d1d5db;
            cursor: not-allowed;
        }
    </style>
</head>
<body>
    <div class="sidebar">
        <h1>🤖 LangGraph Chatbot</h1>
        <button class="new-chat-btn" onclick="newChat()">+ New Chat</button>
        <div class="conversations">
            <h2>Conversations</h2>
            <div id="threadList"></div>
        </div>
    </div>
    
    <div class="main-content">
        <div class="chat-container" id="chatContainer"></div>
        <div class="input-area">
            <div class="input-container">
                <textarea 
                    id="messageInput" 
                    placeholder="Type your message here..." 
                    rows="2"
                    onkeydown="handleKeyPress(event)"
                ></textarea>
                <button id="sendBtn" onclick="sendMessage()">Send</button>
            </div>
        </div>
    </div>
    
    <script>
        let currentThreadId = generateUUID();
        let ws = null;
        let isStreaming = false;
        
        function generateUUID() {
            return 'xxxxxxxx-xxxx-4xxx-yxxx-xxxxxxxxxxxx'.replace(/[xy]/g, function(c) {
                var r = Math.random() * 16 | 0, v = c == 'x' ? r : (r & 0x3 | 0x8);
                return v.toString(16);
            });
        }
        
        async function loadThreads() {
            try {
                const response = await fetch('/api/threads');
                const data = await response.json();
                const threadList = document.getElementById('threadList');
                threadList.innerHTML = '';
                
                data.threads.reverse().forEach(threadId => {
                    const div = document.createElement('div');
                    div.className = 'thread-item' + (threadId === currentThreadId ? ' active' : '');
                    div.textContent = threadId.substring(0, 8) + '...';
                    div.onclick = () => loadConversation(threadId);
                    threadList.appendChild(div);
                });
            } catch (error) {
                console.error('Failed to load threads:', error);
            }
        }
        
        async function loadConversation(threadId) {
            currentThreadId = threadId;
            connectWebSocket();
            
            try {
                const response = await fetch(`/api/conversation/${threadId}`);
                const data = await response.json();
                
                const chatContainer = document.getElementById('chatContainer');
                chatContainer.innerHTML = '';
                
                data.messages.forEach(msg => {
                    addMessage(msg.role, msg.content);
                });
                
                loadThreads();
            } catch (error) {
                console.error('Failed to load conversation:', error);
            }
        }
        
        function newChat() {
            currentThreadId = generateUUID();
            document.getElementById('chatContainer').innerHTML = '';
            connectWebSocket();
            loadThreads();
        }
        
        function connectWebSocket() {
            if (ws) {
                ws.close();
            }
            
            const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
            ws = new WebSocket(`${protocol}//${window.location.host}/ws/${currentThreadId}`);
            
            ws.onmessage = (event) => {
                const data = JSON.parse(event.data);
                
                if (data.type === 'user_message') {
                    addMessage('user', data.content);
                } else if (data.type === 'tool_start') {
                    addToolStatus(`🔧 Using ${data.tool}...`);
                } else if (data.type === 'content') {
                    updateLastAssistantMessage(data.content);
                } else if (data.type === 'tool_end') {
                    removeToolStatus();
                } else if (data.type === 'done') {
                    isStreaming = false;
                    document.getElementById('sendBtn').disabled = false;
                    loadThreads();
                } else if (data.type === 'error') {
                    console.error('Error:', data.message);
                    isStreaming = false;
                    document.getElementById('sendBtn').disabled = false;
                }
            };
            
            ws.onerror = (error) => {
                console.error('WebSocket error:', error);
            };
        }
        
        function addMessage(role, content) {
            const chatContainer = document.getElementById('chatContainer');
            const messageDiv = document.createElement('div');
            messageDiv.className = `message ${role}`;
            
            const contentDiv = document.createElement('div');
            contentDiv.className = 'message-content';
            contentDiv.textContent = content;
            
            messageDiv.appendChild(contentDiv);
            chatContainer.appendChild(messageDiv);
            chatContainer.scrollTop = chatContainer.scrollHeight;
        }
        
        function addToolStatus(text) {
            const chatContainer = document.getElementById('chatContainer');
            const toolDiv = document.createElement('div');
            toolDiv.className = 'tool-status';
            toolDiv.id = 'currentTool';
            toolDiv.textContent = text;
            chatContainer.appendChild(toolDiv);
            chatContainer.scrollTop = chatContainer.scrollHeight;
        }
        
        function removeToolStatus() {
            const toolDiv = document.getElementById('currentTool');
            if (toolDiv) {
                toolDiv.remove();
            }
        }
        
        function updateLastAssistantMessage(content) {
            const chatContainer = document.getElementById('chatContainer');
            let lastMessage = chatContainer.querySelector('.message.assistant:last-child');
            
            if (!lastMessage || isStreaming === false) {
                const messageDiv = document.createElement('div');
                messageDiv.className = 'message assistant';
                
                const contentDiv = document.createElement('div');
                contentDiv.className = 'message-content';
                contentDiv.textContent = content;
                
                messageDiv.appendChild(contentDiv);
                chatContainer.appendChild(messageDiv);
                isStreaming = true;
            } else {
                const contentDiv = lastMessage.querySelector('.message-content');
                contentDiv.textContent += content;
            }
            
            chatContainer.scrollTop = chatContainer.scrollHeight;
        }
        
        function sendMessage() {
            const input = document.getElementById('messageInput');
            const message = input.value.trim();
            
            if (!message || isStreaming) return;
            
            ws.send(JSON.stringify({ content: message }));
            input.value = '';
            document.getElementById('sendBtn').disabled = true;
        }
        
        function handleKeyPress(event) {
            if (event.key === 'Enter' && !event.shiftKey) {
                event.preventDefault();
                sendMessage();
            }
        }
        
        // Initialize
        connectWebSocket();
        loadThreads();
    </script>
</body>
</html>
    """
    return HTMLResponse(content=html_content)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)