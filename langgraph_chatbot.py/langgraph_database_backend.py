from langgraph.graph import StateGraph, START, END
from typing import TypedDict, Annotated
from langchain_core.messages import BaseMessage, HumanMessage
from langchain_groq import ChatGroq
from langgraph.graph.message import add_messages
from langgraph.checkpoint.sqlite import SqliteSaver
from dotenv import load_dotenv
import sqlite3 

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

# Using SQLite as the backend to store chat history
conn = sqlite3.connect(database = 'chatbot.db', check_same_thread=False)
checkpointer = SqliteSaver(conn = conn) 

graph = StateGraph(ChatState)

graph.add_node('chat_node', chat_node)
graph.add_edge(START, 'chat_node')
graph.add_edge('chat_node', END)

chatbot = graph.compile(checkpointer=checkpointer)

def retrieve_all_threads() :

    all_threads = set()
    for checkpoint in checkpointer.list(None)  : # gives generator object which contains chat history

        all_threads.add(checkpoint.config['configurable']['thread_id'])

    return list(all_threads)    