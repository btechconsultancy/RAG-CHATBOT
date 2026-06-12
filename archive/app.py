from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.llms import Ollama
import os
import gradio as gr

VECTORSTORE_PATH = "vectorstore"

def load_system():
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    db = FAISS.load_local(
        VECTORSTORE_PATH, 
        embeddings,
        allow_dangerous_deserialization=True
    )
    retriever = db.as_retriever(search_kwargs={"k": 3})

    # llm = Ollama(model="llama3")
    # Prefer model from environment variable; fallback to smaller model if memory is low
    model_name = os.getenv("LLAMA_MODEL", "llama3")
    try:
        llm = Ollama(model=model_name)
    except Exception as e:
        print("llama3 too large, falling back:", e)
        llm = Ollama(model="llama3-mini")  # smaller fallback
    return retriever, llm


retriever, llm = load_system()

def answer_question(query):
    # 1. Retrieve docs
    docs = retriever.invoke(query)

    # 2. Build context from retrieved docs
    context = "\n\n".join(doc.page_content for doc in docs)

    # 3. Build the prompt manually
    prompt = f"""
You are a RAG assistant. Use ONLY the context below to answer the question.
If the answer is not in the context, say "I don't know".

Context:
{context}

Question: {query}

Answer:
"""

    # 4. Call the LLM
    response = llm.invoke(prompt)

    # 5. Collect sources (preserve unique filenames and optional page numbers)
    sources = []
    for doc in docs:
        metadata = getattr(doc, "metadata", {}) or {}
        source_path = metadata.get("source") or metadata.get("file_path") or "unknown"
        page = metadata.get("page") or metadata.get("page_number")
        if source_path != "unknown":
            filename = os.path.basename(source_path)
        else:
            filename = source_path

        if page is not None:
            sources.append(f"{filename} (page {page})")
        else:
            sources.append(f"{filename}")

    # Remove duplicates while preserving order
    seen = set()
    unique_sources = []
    for s in sources:
        if s not in seen:
            unique_sources.append(s)
            seen.add(s)

    # 6. Return both the answer and the sources as a formatted string
    sources_text = "\n".join(unique_sources) if unique_sources else "No sources found"
    answer_text = response if isinstance(response, str) else str(response)

    return answer_text, sources_text


iface = gr.Interface(
    fn=answer_question,
    inputs="text",
    outputs=[gr.Textbox(lines=8, label="Answer"), gr.Textbox(lines=4, label="Sources")],
    title="RAG Q&A Chatbot",
    description="Ask questions about your PDF documents."
)

iface.launch()
