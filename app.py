## RAG Q&A Conversation With PDF Including Chat History
## This application allows users to upload PDF documents and have a
## conversational Q&A session with the content using RAG (Retrieval-Augmented Generation).

import os
import streamlit as st
from dotenv import load_dotenv
from langchain_classic.chains import create_history_aware_retriever, create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_chroma import Chroma
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_core.chat_history import BaseChatMessageHistory
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_groq import ChatGroq
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader

# Load environment variables from .env file
load_dotenv()

# Set the HuggingFace token from environment for model access
os.environ['HF_TOKEN'] = os.getenv("HF_TOKEN")

# Initialize the HuggingFace embedding model (all-MiniLM-L6-v2 is a lightweight, efficient model)
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

# --- Streamlit UI Setup ---
st.title("Conversational RAG With PDF Uploads and Chat History")
st.write("Upload PDFs and chat with their content")

# Prompt user for their Groq API key (masked input)
api_key = st.text_input("Enter your Groq API key:", type="password")

# Only proceed if the API key is provided
if api_key:
    # Initialize the Groq LLM with the provided API key and llama-3.1-8b-instant model
    llm = ChatGroq(groq_api_key=api_key, model_name="llama-3.1-8b-instant")

    # Session ID input allows users to maintain separate conversation threads
    session_id = st.text_input("Session ID", value="default_session")

    # Initialize the session store for chat histories (persists across Streamlit reruns)
    if 'store' not in st.session_state:
        st.session_state.store = {}

    # File uploader widget accepting multiple PDF files
    uploaded_files = st.file_uploader("Choose a PDF file", type="pdf", accept_multiple_files=True)

    # Process uploaded PDFs
    if uploaded_files:
        documents = []
        for uploaded_file in uploaded_files:
            # Save uploaded file temporarily to disk so PyPDFLoader can read it
            temppdf = f"./temp.pdf"
            with open(temppdf, "wb") as file:
                file.write(uploaded_file.getvalue())
                file_name = uploaded_file.name

            # Load and parse the PDF into document objects
            loader = PyPDFLoader(temppdf)
            docs = loader.load()
            documents.extend(docs)

        # Split documents into smaller chunks for better retrieval accuracy
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=5000, chunk_overlap=500)
        splits = text_splitter.split_documents(documents)

        # Create a Chroma vector store from the document chunks and their embeddings
        vectorstore = Chroma.from_documents(documents=splits, embedding=embeddings)
        retriever = vectorstore.as_retriever()

        # --- Contextualize Question Prompt ---
        # This prompt reformulates the user's question to be standalone
        # (i.e., understandable without the chat history)
        contextualize_q_system_prompt = (
            "Given a chat history and the latest user question "
            "which might reference context in the chat history, "
            "formulate a standalone question which can be understood "
            "without the chat history. Do NOT answer the question, "
            "just reformulate it if needed and otherwise return it as is."
        )
        contextualize_q_prompt = ChatPromptTemplate.from_messages(
            [
                ("system", contextualize_q_system_prompt),
                MessagesPlaceholder("chat_history"),
                ("human", "{input}"),
            ]
        )

        # Create a history-aware retriever that reformulates queries based on chat context
        history_aware_retriever = create_history_aware_retriever(llm, retriever, contextualize_q_prompt)

        # --- Answer Question Prompt ---
        # This prompt instructs the LLM to answer using retrieved context
        system_prompt = (
            "You are an assistant for question-answering tasks. "
            "Use the following pieces of retrieved context to answer "
            "the question. If you don't know the answer, say that you "
            "don't know. Use three sentences maximum and keep the "
            "answer concise."
            "\n\n"
            "{context}"
        )
        qa_prompt = ChatPromptTemplate.from_messages(
            [
                ("system", system_prompt),
                MessagesPlaceholder("chat_history"),
                ("human", "{input}"),
            ]
        )

        # Build the full RAG chain: question_answer_chain handles the LLM response,
        # rag_chain combines retrieval with answer generation
        question_answer_chain = create_stuff_documents_chain(llm, qa_prompt)
        rag_chain = create_retrieval_chain(history_aware_retriever, question_answer_chain)

        def get_session_history(session: str) -> BaseChatMessageHistory:
            """Retrieve or create chat history for a given session ID."""
            if session_id not in st.session_state.store:
                st.session_state.store[session_id] = ChatMessageHistory()
            return st.session_state.store[session_id]

        # Wrap the RAG chain with message history support for conversational context
        conversational_rag_chain = RunnableWithMessageHistory(
            rag_chain, get_session_history,
            input_messages_key="input",
            history_messages_key="chat_history",
            output_messages_key="answer"
        )

        # --- User Input and Response ---
        user_input = st.text_input("Your question:")
        if user_input:
            session_history = get_session_history(session_id)
            # Invoke the conversational RAG chain with the user's question
            response = conversational_rag_chain.invoke(
                {"input": user_input},
                config={
                    "configurable": {"session_id": session_id}
                },
            )
            st.write(st.session_state.store)
            st.write("Assistant:", response['answer'])
            st.write("Chat History:", session_history.messages)
else:
    st.warning("Please enter the Groq API Key")
