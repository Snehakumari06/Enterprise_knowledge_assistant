import os
from utils import load_documents, split_documents, build_vector_store

DATA_DIR = "data"
STORAGE_DIR = "storage"

def main():
    print("Loading documents...")
    docs = load_documents(DATA_DIR)
    print(f"Loaded {len(docs)} raw docs")

    print("Splitting documents...")
    splits = split_documents(docs)
    print(f"Created {len(splits)} chunks")

    print("Building vector store...")
    path = build_vector_store(splits, STORAGE_DIR)
    print(f"Vector store saved to: {path}")

if __name__ == "__main__":
    main()
