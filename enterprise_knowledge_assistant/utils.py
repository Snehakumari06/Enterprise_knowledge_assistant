import os
from dotenv import load_dotenv

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_google_genai import GoogleGenerativeAIEmbeddings

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

def load_documents(data_dir: str):
    docs = []
    for root, _, files in os.walk(data_dir):
        for f in files:
            path = os.path.join(root, f)
            ext = f.lower().split(".")[-1]
            try:
                if ext == "pdf":
                    docs.extend(PyPDFLoader(path).load())
                elif ext in ("txt", "md"):
                    docs.extend(TextLoader(path, encoding="utf-8").load())
            except Exception as e:
                print(f"Skipping {path}: {e}")
    return docs

def split_documents(documents, chunk_size=800, chunk_overlap=150):
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    return splitter.split_documents(documents)

def build_vector_store(splits, storage_dir: str):
    embeddings = GoogleGenerativeAIEmbeddings(
        model="models/embedding-001",
        google_api_key=GEMINI_API_KEY
    )
    vs = FAISS.from_documents(splits, embedding=embeddings)
    os.makedirs(storage_dir, exist_ok=True)
    # Let FAISS/ LangChain manage both index.faiss and index.pkl
    vs.save_local(storage_dir)
    return storage_dir

def load_vector_store(storage_dir: str):
    embeddings = GoogleGenerativeAIEmbeddings(
        model="models/embedding-001",
        google_api_key=GEMINI_API_KEY
    )
    # allow_dangerous_deserialization is required due to pickle
    return FAISS.load_local(storage_dir, embeddings, allow_dangerous_deserialization=True)
