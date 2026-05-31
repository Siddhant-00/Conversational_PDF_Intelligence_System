import os
from dotenv import load_dotenv
import streamlit as st

from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings

from langchain_community.document_loaders import PyPDFLoader
from langchain_community.chat_message_histories import ChatMessageHistory

from langchain_core.chat_history import BaseChatMessageHistory
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables.history import RunnableWithMessageHistory

from langchain_text_splitters import RecursiveCharacterTextSplitter

from langchain.chains import (
    create_history_aware_retriever,
    create_retrieval_chain,
)

from langchain.chains.combine_documents import (
    create_stuff_documents_chain,
)

load_dotenv()

st.set_page_config(
    page_title="Conversational PDF Intelligence System",
    page_icon="📚",
    layout="wide"
)

st.title("📚 Conversational PDF Intelligence System")

st.markdown(
    """
    Ask questions from your uploaded PDFs using
    **RAG (Retrieval Augmented Generation)**.
    """
)

st.sidebar.title("⚙️ Settings")

try:
    api_key = st.secrets["GROQ_API_KEY"]
except:
    api_key = st.sidebar.text_input(
        "Enter Groq API Key",
        type="password"
    )

session_id = st.sidebar.text_input(
    "Session ID",
    value="default_session"
)

if "store" not in st.session_state:
    st.session_state.store = {}


def get_session_history(
    session: str
) -> BaseChatMessageHistory:
    if session not in st.session_state.store:
        st.session_state.store[session] = ChatMessageHistory()

    return st.session_state.store[session]


uploaded_files = st.file_uploader(
    "Upload PDF Documents",
    type="pdf",
    accept_multiple_files=True
)

if api_key and uploaded_files:

    llm = ChatGroq(
        groq_api_key=api_key,
        model_name="llama-3.3-70b-versatile"
    )

    @st.cache_resource
    def load_embeddings():
        return HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    embeddings = load_embeddings()
    documents = []

    for uploaded_file in uploaded_files:
        temp_path = f"temp_{uploaded_file.name}"

        with open(temp_path, "wb") as f:
            f.write(uploaded_file.getvalue())

        loader = PyPDFLoader(temp_path)
        docs = loader.load()

        documents.extend(docs)

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )

    splits = text_splitter.split_documents(documents)

    st.sidebar.header("📊 Analytics")

    st.sidebar.metric(
        "Documents Loaded",
        len(uploaded_files)
    )

    st.sidebar.metric(
        "Chunks Created",
        len(splits)
    )

    st.sidebar.metric(
        "Session",
        session_id
    )

    vectorstore = FAISS.from_documents(
        documents=splits,
        embedding=embeddings
    )

    retriever = vectorstore.as_retriever(
        search_kwargs={"k": 5}
    )

    contextualize_q_system_prompt = """
    Given a chat history and the latest user question
    which might reference context in the chat history,
    formulate a standalone question that can be
    understood without the chat history.

    Do NOT answer the question.
    """

    contextualize_q_prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                contextualize_q_system_prompt
            ),
            MessagesPlaceholder("chat_history"),
            ("human", "{input}")
        ]
    )

    history_aware_retriever = create_history_aware_retriever(
        llm,
        retriever,
        contextualize_q_prompt
    )

    system_prompt = """
    You are an intelligent assistant for
    question-answering tasks.

    Use the provided context to answer.

    If the answer is not available in the
    context, clearly say:

    "I could not find that information
    in the uploaded documents."

    Keep responses concise and accurate.

    Context:
    {context}
    """

    qa_prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                system_prompt
            ),
            MessagesPlaceholder("chat_history"),
            ("human", "{input}")
        ]
    )

    question_answer_chain = create_stuff_documents_chain(
        llm,
        qa_prompt
    )

    rag_chain = create_retrieval_chain(
        history_aware_retriever,
        question_answer_chain
    )

    conversational_rag_chain = RunnableWithMessageHistory(
        rag_chain,
        get_session_history,
        input_messages_key="input",
        history_messages_key="chat_history",
        output_messages_key="answer"
    )

    user_input = st.text_input(
        "Ask a question about your documents:"
    )

    if user_input:

        session_history = get_session_history(
            session_id
        )

        response = conversational_rag_chain.invoke(
            {"input": user_input},
            config={
                "configurable": {
                    "session_id": session_id
                }
            }
        )

        st.markdown("## 🤖 Answer")

        st.write(
            response["answer"]
        )

        if "context" in response:

            st.markdown("## 📄 Source Pages")

            pages = set()

            for doc in response["context"]:
                page = doc.metadata.get("page")

                if page is not None:
                    pages.add(page + 1)

            if pages:
                for p in sorted(pages):
                    st.write(f"Page {p}")

        st.sidebar.header(
            "🔍 Retrieved Chunks"
        )

        retrieved_docs = retriever.invoke(
            user_input
        )

        for idx, doc in enumerate(
            retrieved_docs,
            start=1
        ):
            st.sidebar.write(
                f"Chunk {idx}"
            )

            st.sidebar.caption(
                doc.page_content[:200]
            )

        chat_text = "\n".join(
            [
                str(msg)
                for msg in session_history.messages
            ]
        )

        st.download_button(
            label="⬇️ Download Chat History",
            data=chat_text,
            file_name="chat_history.txt",
            mime="text/plain"
        )

else:
    st.info(
        "Enter your Groq API key and upload PDF files to start chatting."
    )