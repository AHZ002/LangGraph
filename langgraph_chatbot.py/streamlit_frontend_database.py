import streamlit as st
from langgraph_database_backend import chatbot, retrieve_all_threads
from langchain_core.messages import HumanMessage
import uuid


# ---------------------------------------------- Utility Functions -------------------------------------------------

def generate_thread_id():

    thread_id = uuid.uuid4()

    return thread_id

def reset_chat():

    thread_id = generate_thread_id()
    st.session_state['thread_id'] = thread_id
    add_thread(st.session_state['thread_id'])
    st.session_state['message_history'] = []

def add_thread(thread_id, thread_name=None):

    if thread_id not in st.session_state['chat_threads']:

        st.session_state['chat_threads'].append(thread_id)
        if thread_name:
            st.session_state['thread_names'][thread_id] = thread_name
        else:
            st.session_state['thread_names'][thread_id] = "New Chat"

def load_conversation(thread_id):

    state = chatbot.get_state(config= {'configurable' : {'thread_id': thread_id}})
    if state.values and 'messages' in state.values:
        return state.values['messages']
    return []
        


# ---------------------------------------------- Session Setup -------------------------------------------------

if 'message_history' not in st.session_state:  # seession_state is itself a dict,it store message history and messages do not get lost on reexecuting the whole script
    st.session_state['message_history'] = []

if 'thread_id' not in st.session_state:

    st.session_state['thread_id'] = generate_thread_id()

if 'chat_threads' not in st.session_state:

    st.session_state['chat_threads'] = retrieve_all_threads()

if 'thread_names' not in st.session_state:

    st.session_state['thread_names'] = {}

add_thread(st.session_state['thread_id'])

# ---------------------------------------------- Sidebar UI -------------------------------------------------

st.sidebar.title("LangGraph Chatbot")

if st.sidebar.button('New Chat') :

    reset_chat()

st.sidebar.header('My Conversations')

for thread_id in st.session_state['chat_threads'][::-1] :  # reverse order to show latest chat on top

    thread_name = st.session_state['thread_names'].get(thread_id, str(thread_id))

    if st.sidebar.button(thread_name, key=str(thread_id)):

        st.session_state['thread_id'] = thread_id
        messages = load_conversation(thread_id)

        temp_messages = []

        for msg in messages :

            if isinstance(msg, HumanMessage):

                role = 'user'

            else:

                role = 'assistant'

            temp_messages.append({"role": role, "content": msg.content})     

        st.session_state['message_history'] = temp_messages    


# ---------------------------------------------- -------------------------------------------------


# loadinf the conversation history
for message in st.session_state['message_history']: 

    with st.chat_message(message["role"]):

        st.text(message["content"])

user_input = st.chat_input('Type here')

CONFIG = {'configurable' : {'thread_id': st.session_state['thread_id']}}

if user_input:

    # first add the mesage to message history
    st.session_state['message_history'].append({"role": "user", "content": user_input})

    if len(st.session_state['message_history']) == 1:
        thread_name = user_input[:50] + "..." if len(user_input) > 50 else user_input
        st.session_state['thread_names'][st.session_state['thread_id']] = thread_name

    with st.chat_message("user"):

        st.text(user_input)

    with st.chat_message("assistant"):

        ai_message = st.write_stream(
            (message_chunk.content for message_chunk, metadata in chatbot.stream(

                {'messages': [HumanMessage(content=user_input)]},
                 config=CONFIG,
                 stream_mode = 'messages'
            ))
            
        )
    # add the mesage to message history
    st.session_state['message_history'].append({"role": "assistant", "content": ai_message})