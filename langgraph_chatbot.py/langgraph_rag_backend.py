# langgraph_tools_backend.py

from langgraph.graph import StateGraph, START
from typing import TypedDict, Annotated
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langchain_groq import ChatGroq
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_core.tools import tool
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter
from dotenv import load_dotenv
import sqlite3
import requests
import logging
import tempfile
import os

load_dotenv()

# -------------------
# Logging Setup
# -------------------
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# -------------------
# 1. LLM
# -------------------
llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    temperature=0
)

# -------------------
# 2. System Prompt
#    Forces the LLM to prefer rag_tool for any document/resume related queries
# -------------------
SYSTEM_PROMPT = SystemMessage(content="""You are a helpful assistant with access to the following tools:
- rag_tool: Use this tool FIRST and ALWAYS when the user asks ANYTHING about an uploaded document, resume, PDF, or file. This includes questions about a person's background, skills, experience, internships, projects, education, or any content that would be found in a document the user has uploaded. Do NOT use web search for these questions.
- search_tool: Use ONLY for general knowledge questions, current events, or information NOT related to any uploaded document.
- get_stock_price: Use for stock price lookups.
- calculator: Use for arithmetic operations.

CRITICAL RULE: If the user has uploaded a document (resume, PDF, report, etc.), always call rag_tool first for any question that could be answered from that document. Never use DuckDuckGo search to answer questions about uploaded documents.""")

# -------------------
# 3. Global Retriever State
# -------------------
_retriever = None
_retriever_error = "No PDF has been uploaded yet. Please upload a PDF from the sidebar."


def build_retriever_from_file(pdf_bytes: bytes, filename: str) -> tuple[bool, str]:
    """
    Build a FAISS retriever from uploaded PDF bytes.
    Updates the global _retriever and _retriever_error.
    Returns (success: bool, message: str).
    """
    global _retriever, _retriever_error

    tmp_path = None
    try:
        # Write bytes to a temporary file so PyPDFLoader can read it
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(pdf_bytes)
            tmp_path = tmp.name

        logger.info(f"Loading PDF: {filename}")
        loader = PyPDFLoader(tmp_path)
        docs = loader.load()

        if not docs:
            _retriever = None
            _retriever_error = f"'{filename}' is empty or could not be parsed."
            return False, _retriever_error

        # Chunk the document
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200
        )
        chunks = splitter.split_documents(docs)

        if not chunks:
            _retriever = None
            _retriever_error = f"Could not split '{filename}' into chunks."
            return False, _retriever_error

        # Embed and index
        logger.info("Building embeddings and FAISS index...")
        embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        )
        vector_store = FAISS.from_documents(chunks, embeddings)
        _retriever = vector_store.as_retriever(
            search_type="similarity",
            search_kwargs={"k": 4}
        )

        _retriever_error = None
        logger.info("Retriever built successfully.")
        return True, f"✅ '{filename}' indexed successfully ({len(chunks)} chunks)."

    except Exception as e:
        _retriever = None
        _retriever_error = f"Failed to process '{filename}': {str(e)}"
        logger.error(_retriever_error)
        return False, _retriever_error

    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.remove(tmp_path)


# -------------------
# 4. Tools
# -------------------

search_tool = DuckDuckGoSearchRun(region="us-en")


@tool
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
                return {"error": "Division by zero is not allowed."}
            result = first_num / second_num
        else:
            return {"error": f"Unsupported operation '{operation}'. Use: add, sub, mul, div."}

        return {
            "first_num": first_num,
            "second_num": second_num,
            "operation": operation,
            "result": result
        }
    except Exception as e:
        return {"error": f"Calculator error: {str(e)}"}


@tool
def get_stock_price(symbol: str) -> dict:
    """
    Fetch the latest stock price for a given ticker symbol (e.g. 'AAPL', 'TSLA')
    using the Alpha Vantage API.
    """
    try:
        url = (
            f"https://www.alphavantage.co/query"
            f"?function=GLOBAL_QUOTE&symbol={symbol}&apikey=C9PE94QUEW9VWGFM"
        )
        response = requests.get(url, timeout=10)
        response.raise_for_status()
        data = response.json()

        if "Global Quote" not in data or not data["Global Quote"]:
            return {"error": f"No stock data found for symbol '{symbol}'."}

        return data

    except requests.exceptions.Timeout:
        return {"error": "Stock price request timed out. Please try again."}
    except requests.exceptions.RequestException as e:
        return {"error": f"Network error while fetching stock price: {str(e)}"}
    except Exception as e:
        return {"error": f"Unexpected error: {str(e)}"}


@tool
def rag_tool(query: str) -> dict:
    """
    PRIMARY TOOL FOR DOCUMENT QUESTIONS.
    Use this tool for ANY question about an uploaded document, resume, PDF, or file.
    This includes: person's name, skills, experience, education, projects, internships,
    certifications, contact info, work history, or any content from the uploaded file.
    Always prefer this tool over web search when a document has been uploaded.
    Do NOT use DuckDuckGo for questions that can be answered from the uploaded document.
    """
    global _retriever, _retriever_error

    # Guard: no PDF uploaded yet
    if _retriever is None:
        return {"error": _retriever_error}

    try:
        if not query or not query.strip():
            return {"error": "Query is empty. Please provide a valid question."}

        logger.info(f"RAG retrieval for: {query}")
        retrieved_docs = _retriever.invoke(query)

        if not retrieved_docs:
            return {
                "query": query,
                "answer": "No relevant information was found in the document for your query.",
                "context": [],
                "metadata": []
            }

        context_chunks = [doc.page_content for doc in retrieved_docs]
        metadata = [doc.metadata for doc in retrieved_docs]
        context_text = "\n\n".join(context_chunks)

        prompt = (
            f"You are a helpful assistant. Using ONLY the context below, "
            f"answer the user's question clearly and concisely. "
            f"Do not make up information. If the answer is not in the context, say so.\n\n"
            f"Context:\n{context_text}\n\n"
            f"Question: {query}\n\n"
            f"Answer:"
        )

        llm_response = llm.invoke(prompt)
        answer = llm_response.content if hasattr(llm_response, "content") else str(llm_response)

        if not answer or not answer.strip():
            return {
                "query": query,
                "answer": "The model did not return a response. Please try rephrasing.",
                "context": context_chunks,
                "metadata": metadata
            }

        return {
            "query": query,
            "answer": answer,
            "context": context_chunks,
            "metadata": metadata
        }

    except Exception as e:
        logger.error(f"RAG tool error: {str(e)}")
        return {"error": f"RAG tool encountered an unexpected error: {str(e)}"}


# -------------------
# 5. Bind Tools to LLM
# -------------------
tools = [search_tool, get_stock_price, calculator, rag_tool]
llm_with_tools = llm.bind_tools(tools)

# -------------------
# 6. State
# -------------------
class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]

# -------------------
# 7. Nodes
# -------------------
def chat_node(state: ChatState):
    """
    LLM node. Prepends the system prompt on every invocation to enforce
    tool selection priority, then responds or requests a tool call.
    """
    messages = state["messages"]

    # Prepend system prompt if not already present
    if not messages or not isinstance(messages[0], SystemMessage):
        messages = [SYSTEM_PROMPT] + list(messages)

    response = llm_with_tools.invoke(messages)
    return {"messages": [response]}


tool_node = ToolNode(tools)

# -------------------
# 8. Checkpointer
# -------------------
conn = sqlite3.connect(database="chatbot.db", check_same_thread=False)
checkpointer = SqliteSaver(conn=conn)

# -------------------
# 9. Graph
# -------------------
graph = StateGraph(ChatState)
graph.add_node("chat_node", chat_node)
graph.add_node("tools", tool_node)

graph.add_edge(START, "chat_node")
graph.add_conditional_edges("chat_node", tools_condition)
graph.add_edge("tools", "chat_node")

chatbot = graph.compile(checkpointer=checkpointer)

# -------------------
# 10. Helper
# -------------------
def retrieve_all_threads() -> list:
    """Return all thread IDs stored in the SQLite checkpoint database."""
    all_threads = set()
    try:
        for checkpoint in checkpointer.list(None):
            all_threads.add(checkpoint.config["configurable"]["thread_id"])
    except Exception as e:
        logger.error(f"Failed to retrieve threads: {str(e)}")
    return list(all_threads)