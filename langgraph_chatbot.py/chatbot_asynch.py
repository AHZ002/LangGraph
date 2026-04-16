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

import requests
import random

import asyncio

load_dotenv()

llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    temperature=0
)

@tool # Use tool decorator for creating Custom tool 
def calculator(first_num: float, second_num: float, operation: str) -> dict:
    """
    Perform a basic arithmetic operation on two numbers.
    Supported operations: add, sub, mul, div
    """
    try:
        if operation == "add":

            result = first_num + second_num

        elif operation == "sub":

            result = first_num - second_num

        elif operation == "mul":

            result = first_num * second_num

        elif operation == "div":

            if second_num == 0:

                return {"error": "Division by zero is not allowed"}
            
            result = first_num / second_num

        else:
            return {"error": f"Unsupported operation '{operation}'"}
        
        return {"first_num": first_num, "second_num": second_num, "operation": operation, "result": result}
    
    except Exception as e:

        return {"error": str(e)}
    
# Make tool lost

tools = [calculator]

# Make the LLM tool-aware

llm_with_tools = llm.bind_tools(tools) #bind_tools() does not run tools. It only lets the LLM ask for them.

#State

class ChatState(TypedDict) :

    messages: Annotated[list[BaseMessage], add_messages] 

def build_graph() :

    async def chat_node(state: ChatState):

        """LLM node that may answer or request a tool call."""
        messages = state["messages"]
        response = await llm_with_tools.ainvoke(messages)

        # Async = “start something and don’t freeze”Instead of:“Wait here until it finishes”Async says:“Start it, and come back when it’s done”

        #awiat : “Pause THIS function until the async task finishes,but let Python run other async tasks meanwhile”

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

    chatbot = build_graph()

    result = await chatbot.ainvoke({"messages": [HumanMessage(content="'Find the modulus of 132354 and 23 and give the answer like a cricket commentator")]})  # ainvoke : async invoke

    print(result["messages"][-1].content)

if __name__ == '__main__':

    asyncio.run(main())