import streamlit as st
from langgraph_backend import chatbot
from langchain_core.messages import HumanMessage


CONFIG = {'configurable' : {'thread_id': 'thread-1'}}


if 'message_history' not in st.session_state:  # seession_state is itself a dict,it store message history and messages do not get lost on reexecuting the whole script
    st.session_state['message_history'] = []

# loadinf the conversation history
for message in st.session_state['message_history']: 

    with st.chat_message(message["role"]):

        st.text(message["content"])

user_input = st.chat_input('Type here')

if user_input:

    # first add the mesage to message history
    st.session_state['message_history'].append({"role": "user", "content": user_input})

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
