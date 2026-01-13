from langgraph.graph import StateGraph, START, END
from typing import TypedDict, Annotated
from langchain_core.messages import BaseMessage, HumanMessage
from langchain_groq import ChatGroq
from langgraph.graph.message import add_messages
from langgraph.checkpoint.memory import InMemorySaver
from dotenv import load_dotenv

load_dotenv()

llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    temperature=0
)

class ChatState(TypedDict) :
    
    messages: Annotated[list[BaseMessage], add_messages]

def chat_node(state: ChatState) :

    # take user query from state
    messages = state['messages']

    # send query to llm
    response = llm.invoke(messages)

    # store response in state
    return {'messages': [response]}

checkpointer = InMemorySaver() # in-memory (saves in RAM) checkpointer to save state of each interaction

graph = StateGraph(ChatState)

graph.add_node('chat_node', chat_node)
graph.add_edge(START, 'chat_node')
graph.add_edge('chat_node', END)

chatbot = graph.compile(checkpointer=checkpointer)