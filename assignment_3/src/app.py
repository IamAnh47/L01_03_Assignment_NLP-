import streamlit as st
from rag_engine import get_rag_response
import time

st.set_page_config(page_title="Legal Contract Assistant", page_icon="⚖️", layout="wide")

with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/9338/9338142.png", width=100)
    st.title("System Configuration")
    st.info("RAG system for contract semantic analysis using LM Studio.")
    
    st.markdown("---")
    num_k = st.slider("Context Retrieval (Top K clauses):", min_value=1, max_value=5, value=2)
    st.caption("Number of contract clauses the system will read to find the answer.")
    st.markdown("---")
    
    if st.button("Clear Chat History"):
        st.session_state.messages = [{"role": "assistant", "content": "Hello! How can I help you with the contract terms today?"}]
        st.rerun()

    st.markdown("---")
    st.write("**Developed by:** Group 03 - Class L01")
    st.write("**Project:** Natural Language Processing")

st.title("AI Legal Contract Assistant")
st.write("Ask any questions regarding conditions, obligations, rights, or penalties in your contract.")

if "messages" not in st.session_state:
    st.session_state.messages = [{"role": "assistant", "content": "Hello! How can I help you with the contract terms today?"}]

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if prompt := st.chat_input("E.g.: How much is the advertising fee?"):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
        
    with st.chat_message("assistant"):
        with st.spinner("Searching the contract..."):
            answer, source_docs = get_rag_response(prompt, k=num_k)
            
            message_placeholder = st.empty()
            full_response = ""
            
            for chunk in answer.split(" "): 
                full_response += chunk + " "
                time.sleep(0.015)
                message_placeholder.markdown(full_response + "▌")
            message_placeholder.markdown(full_response)
            
            if source_docs:
                with st.expander("View referenced contract clauses"):
                    for i, doc in enumerate(source_docs):
                        st.markdown(f"**Clause {doc.metadata.get('clause_id', 'N/A')}:** {doc.page_content}")
                        st.caption(f"Intent: {doc.metadata.get('intent', 'N/A')}")
            
    st.session_state.messages.append({"role": "assistant", "content": full_response})