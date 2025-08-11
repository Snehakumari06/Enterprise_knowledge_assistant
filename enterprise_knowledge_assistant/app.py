import os
import streamlit as st
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import SystemMessage, HumanMessage
from utils import load_vector_store

load_dotenv()
import os
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")

CHAT_MODEL = os.getenv("CHAT_MODEL", "gemini-1.5-flash")
STORAGE_DIR = "storage"

st.set_page_config(page_title="Enterprise Knowledge Assistant (Gemini)", layout="wide")
st.title("📚 Enterprise Knowledge Assistant — Gemini Edition (Fixed)")

with st.sidebar:
    st.header("Settings")
    chat_model = st.text_input("Chat model", value=CHAT_MODEL)
    st.markdown("**Status:** Index must exist in `storage/` (run `python ingest.py` first).")

if not os.path.exists(os.path.join(STORAGE_DIR, "index.faiss")):
    st.warning("No index found. Please run `python ingest.py` to create the FAISS index from your documents.")
else:
    vs = load_vector_store(STORAGE_DIR)
    retriever = vs.as_retriever(search_type="similarity", search_kwargs={"k": 5})

    if "history" not in st.session_state:
        st.session_state.history = []

    user_input = st.text_area("Ask a question about your documents:", height=100, placeholder="e.g., Summarize the security policies from the handbook.")
    if st.button("Ask"):
        if not user_input.strip():
            st.warning("Please enter a question.")
        else:
            with st.spinner("Retrieving context..."):
                docs = retriever.get_relevant_documents(user_input)
                context = "\n\n".join([d.page_content[:1200] for d in docs])

            system_prompt = (
                "You are an enterprise knowledge assistant. Answer using ONLY the provided context. "
                "If the answer is not in context, say 'I cannot find this in the documents.'"
            )
            llm = ChatGoogleGenerativeAI(
    model=chat_model,
    temperature=0,
    google_api_key=GEMINI_API_KEY
)


            messages = [
                SystemMessage(content=system_prompt),
                HumanMessage(content=f"Context:\n{context}\n\nQuestion: {user_input}")
            ]

            resp = llm.invoke(messages)
            answer = resp.content

            st.session_state.history.append((user_input, answer))

    st.subheader("Conversation")
    for q, a in st.session_state.history[::-1]:
        st.markdown(f"**You:** {q}")
        st.markdown(f"**Assistant:** {a}")
