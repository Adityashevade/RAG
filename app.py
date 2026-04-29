import streamlit as st
import os
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_ollama import ChatOllama
from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage

# --- PAGE CONFIGURATION ---
st.set_page_config(page_title="Finance RAG Assistant", layout="centered")
st.title("Financial Document Assistant")

# Hide logs to keep terminal clean
os.environ["TRANSFORMERS_VERBOSITY"] = "error"
os.environ["STREAMLIT_LOG_LEVEL"] = "error"

# --- INITIALIZE AI COMPONENTS ---
@st.cache_resource
def load_rag_chain():
    # 1. Load the local HuggingFace embedding model
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    
    # 2. Load your saved FAISS database
    vector_db = FAISS.load_local(
        folder_path="./finance_faiss_db", 
        embeddings=embeddings, 
        allow_dangerous_deserialization=True
    )
    
    # 3. Setup the local LLM (Phi-3 is faster for your Ryzen 5)
    llm = ChatOllama(model="phi3", temperature=0)
    
    # 4. Setup the instructions with Chat History support
    system_prompt = (
        "You are a financial assistant. Use the following context to answer the question. "
        "Context: {context}"
    )
    
    # Contextualize prompt to handle conversation flow
    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        MessagesPlaceholder(variable_name="chat_history"), # This holds previous messages
        ("human", "{input}"),
    ])
    
    # 5. Connect it all together
    qa_chain = create_stuff_documents_chain(llm, prompt)
    # Using k=2 to speed up your Ryzen 5 processor
    retriever = vector_db.as_retriever(search_kwargs={"k": 2})
    return create_retrieval_chain(retriever, qa_chain)

rag_chain = load_rag_chain()

# --- CHAT HISTORY MANAGEMENT ---
# This list stores the actual message objects for the AI's "memory"
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# This list stores simple text for displaying in the UI
if "display_history" not in st.session_state:
    st.session_state.display_history = []

# Display older prompts and responses on screen (like ChatGPT)
for msg in st.session_state.display_history:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# --- CHAT INPUT ---
if user_query := st.chat_input("Ask a question about your financial documents..."):
    # 1. Show user message
    st.session_state.display_history.append({"role": "user", "content": user_query})
    with st.chat_message("user"):
        st.markdown(user_query)

    # 2. Generate AI response
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            # We pass the conversation history so the AI remembers previous context
            response = rag_chain.invoke({
                "input": user_query,
                "chat_history": st.session_state.chat_history
            })
            answer = response["answer"]
            st.markdown(answer)
            
    # 3. Update History
    # Update AI memory with the latest exchange
    st.session_state.chat_history.extend([
        HumanMessage(content=user_query),
        AIMessage(content=answer)
    ])
    
    # Update display history
    st.session_state.display_history.append({"role": "assistant", "content": answer})