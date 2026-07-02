import streamlit as st
from rag_engine import MedicalRAG

st.title("Medical RAG Assistant")

@st.cache_resource
def get_engine():
    return MedicalRAG()

engine=get_engine()

if "messages" not in st.session_state:
    st.session_state.messages=[{"role":"assistant","content":"How can I help you today"}]

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if prompt :=st.chat_input("Ask a medical question... "):
    st.session_state.messages.append({"role":"user","content":prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
    with st.chat_message("assistant"):
        ans=engine.generate_answer(prompt)
        st.markdown(ans)
        st.session_state.messages.append({"role":"assistant","content":ans})