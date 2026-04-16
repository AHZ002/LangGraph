from langgraph.graph import StateGraph, START, END
from typing import TypedDict, Annotated
from langchain_core.messages import BaseMessage, HumanMessage
from langchain_groq import ChatGroq
from langgraph.graph.message import add_messages
from langgraph.checkpoint.sqlite import SqliteSaver
from dotenv import load_dotenv

from langgraph.prebuilt import ToolNode, tools_condition
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_core.tools import tool
from langchain_mcp_adapters.client import MultiServerMCPClient

import requests
import random
import asyncio
import os
import sys

load_dotenv()

llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    temperature=0
)

# Get the directory where this script is located
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
MATH_SERVER_PATH = os.path.join(SCRIPT_DIR, "math_server.py")

# MCP Client connecting to local math server
client = MultiServerMCPClient(
    {
        "math": {
            "transport": "stdio",
            "command": sys.executable,  # Use the current Python interpreter
            "args": [MATH_SERVER_PATH],  # Full path to math_server.py
        }
    }
)

#State

class ChatState(TypedDict) :

    messages: Annotated[list[BaseMessage], add_messages] 

async def build_graph() :

    tools = await client.get_tools()

    llm_with_tools = llm.bind_tools(tools)

    async def chat_node(state: ChatState):

        """LLM node that may answer or request a tool call."""
        messages = state["messages"]
        response = await llm_with_tools.ainvoke(messages)

        # Async = "start something and don't freeze"Instead of:"Wait here until it finishes"Async says:"Start it, and come back when it's done"

        #awiat : "Pause THIS function until the async task finishes,but let Python run other async tasks meanwhile"

        return {"messages": [response]}

    tool_node = ToolNode(tools) #ToolNode is a built in function, we pass the tools in it
                                # it is already asynchronus

    # graph structure

    graph = StateGraph(ChatState)

    graph.add_node("chat_node", chat_node)
    graph.add_node("tools", tool_node)

    graph.add_edge(START, "chat_node") 

    #if llm asked for a tool go to tool node else finish

    graph.add_conditional_edges("chat_node", tools_condition) # tools_condition is tools_condition is a prebuilt function provided by LangGraph, it decides if llm should use tool if yes then which one.

    graph.add_edge("tools", "chat_node")

    chatbot = graph.compile()

    return chatbot    

async def main() :

    print(f"Looking for math_server.py at: {MATH_SERVER_PATH}")
    
    if not os.path.exists(MATH_SERVER_PATH):
        print(f"ERROR: math_server.py not found at {MATH_SERVER_PATH}")
        print("Make sure math_server.py is in the same directory as this script!")
        return
    
    print("Connecting to MCP server...")
    
    chatbot = await build_graph()
    
    print("MCP server connected! Running query...")

    result = await chatbot.ainvoke({"messages": [HumanMessage(content="Find the modulus of 132354 and 23 and give the answer like a cricket commentator")]})  # ainvoke : async invoke

    print("\n" + "="*50)
    print("RESULT:")
    print("="*50)
    print(result["messages"][-1].content)

if __name__ == '__main__':

    asyncio.run(main())