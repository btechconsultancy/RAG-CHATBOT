import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings

DATA_PATH = "data"
VECTORSTORE_PATH = "vectorstore"

def load_documents():
    docs = []
    for file in os.listdir(DATA_PATH):
        if file.lower().endswith(".pdf"):
            loader = PyPDFLoader(os.path.join(DATA_PATH, file))
            docs.extend(loader.load())
    return docs

def main():
    print("Loading PDF files...")
    docs = load_documents()

    print(f"Loaded {len(docs)} pages. Chunking...")
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
    chunks = splitter.split_documents(docs)

    print(f"Generated {len(chunks)} chunks. Embedding...")
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

    print("Building FAISS index...")
    db = FAISS.from_documents(chunks, embeddings)

    db.save_local(VECTORSTORE_PATH)
    print("Vectorstore saved!")

if __name__ == "__main__":
    main()
