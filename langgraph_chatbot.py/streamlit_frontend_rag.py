# streamlit_frontend_tool.py

import streamlit as st
from langgraph_rag_backend import (
    chatbot,
    retrieve_all_threads,
    build_retriever_from_file
)
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage
import uuid


# ---------------------------------------------- Utility Functions -------------------------------------------------

def generate_thread_id():
    """Generate a unique thread ID for a new conversation."""
    return uuid.uuid4()


def reset_chat():
    """Clear current chat and start a fresh thread."""
    thread_id = generate_thread_id()
    st.session_state["thread_id"] = thread_id
    add_thread(thread_id)
    st.session_state["message_history"] = []


def add_thread(thread_id):
    """Add a thread ID to the sidebar list if not already tracked."""
    if thread_id not in st.session_state["chat_threads"]:
        st.session_state["chat_threads"].append(thread_id)


def load_conversation(thread_id):
    """Load persisted messages for a thread from the LangGraph checkpointer."""
    try:
        state = chatbot.get_state(
            config={"configurable": {"thread_id": thread_id}}
        )
        return state.values.get("messages", [])
    except Exception as e:
        st.warning(f"Could not load conversation: {e}")
        return []


# ---------------------------------------------- Session State Setup -------------------------------------------------

if "message_history" not in st.session_state:
    st.session_state["message_history"] = []

if "thread_id" not in st.session_state:
    st.session_state["thread_id"] = generate_thread_id()

if "chat_threads" not in st.session_state:
    st.session_state["chat_threads"] = retrieve_all_threads()

# Track which PDF filename has already been indexed to avoid re-processing
if "indexed_pdf_name" not in st.session_state:
    st.session_state["indexed_pdf_name"] = None

add_thread(st.session_state["thread_id"])

# ---------------------------------------------- Sidebar UI -------------------------------------------------

st.sidebar.title("LangGraph Chatbot")

# ---- PDF Upload Section ----
st.sidebar.markdown("---")
st.sidebar.header("📄 PDF Knowledge Base")

uploaded_pdf = st.sidebar.file_uploader(
    label="Upload a PDF to enable RAG",
    type=["pdf"],
    help="Upload a PDF document. The chatbot will answer questions from it using the RAG tool."
)

if uploaded_pdf is not None:
    # Only re-index if a new file is uploaded
    if uploaded_pdf.name != st.session_state["indexed_pdf_name"]:
        with st.sidebar.status(f"Indexing '{uploaded_pdf.name}'...", expanded=True) as status:
            pdf_bytes = uploaded_pdf.read()
            success, message = build_retriever_from_file(pdf_bytes, uploaded_pdf.name)
            if success:
                st.session_state["indexed_pdf_name"] = uploaded_pdf.name
                status.update(label=message, state="complete", expanded=False)
            else:
                status.update(label=f"❌ {message}", state="error", expanded=True)
    else:
        st.sidebar.success(f"✅ '{uploaded_pdf.name}' is loaded and ready.")
else:
    if st.session_state["indexed_pdf_name"] is None:
        st.sidebar.info("No PDF uploaded. Upload one above to use the RAG tool.")

st.sidebar.markdown("---")

# ---- Chat Controls ----
if st.sidebar.button("New Chat"):
    reset_chat()

st.sidebar.header("My Conversations")

for thread_id in st.session_state["chat_threads"][::-1]:
    if st.sidebar.button(str(thread_id), key=str(thread_id)):
        st.session_state["thread_id"] = thread_id
        messages = load_conversation(thread_id)

        temp_messages = []
        for msg in messages:
            if isinstance(msg, HumanMessage):
                role = "user"
            else:
                role = "assistant"
            if msg.content:
                temp_messages.append({"role": role, "content": msg.content})

        st.session_state["message_history"] = temp_messages

# ---------------------------------------------- Chat Display -------------------------------------------------

for message in st.session_state["message_history"]:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# ---------------------------------------------- Chat Input -------------------------------------------------

user_input = st.chat_input("Type here")

if user_input:

    st.session_state["message_history"].append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    CONFIG = {
        "configurable": {"thread_id": st.session_state["thread_id"]},
        "metadata": {"thread_id": st.session_state["thread_id"]},
        "run_name": "chat_turn",
    }

    with st.chat_message("assistant"):

        status_holder = {"box": None}

        def ai_only_stream():
            """Stream AIMessage tokens; show status widget during tool calls."""
            for message_chunk, metadata in chatbot.stream(
                {"messages": [HumanMessage(content=user_input)]},
                config=CONFIG,
                stream_mode="messages",
            ):
                # Show/update tool status on ToolMessage frames
                if isinstance(message_chunk, ToolMessage):
                    tool_name = getattr(message_chunk, "name", "tool")
                    if status_holder["box"] is None:
                        status_holder["box"] = st.status(
                            f"🔧 Using `{tool_name}` …", expanded=True
                        )
                    else:
                        status_holder["box"].update(
                            label=f"🔧 Using `{tool_name}` …",
                            state="running",
                            expanded=True,
                        )

                # Yield only non-empty AIMessage content
                if isinstance(message_chunk, AIMessage) and message_chunk.content:
                    yield message_chunk.content

        ai_message = st.write_stream(ai_only_stream())

        if status_holder["box"] is not None:
            status_holder["box"].update(
                label="✅ Tool finished",
                state="complete",
                expanded=False
            )

    if ai_message:
        st.session_state["message_history"].append(
            {"role": "assistant", "content": ai_message}
        )