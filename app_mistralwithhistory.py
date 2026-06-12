from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.llms import Ollama
import os
import gradio as gr
from spellchecker import SpellChecker

spell = SpellChecker()

def normalize_query(query: str) -> str:
    tokens = query.split()
    corrected_tokens = []
    for t in tokens:
        # Preserve acronyms (all-caps) and only correct unknown words
        if t.isupper() and len(t) > 1:
            corrected_tokens.append(t)
        elif t.lower() in spell:
            corrected_tokens.append(t)
        else:
            corrected_tokens.append(spell.correction(t) or t)
    return " ".join(corrected_tokens)

VECTORSTORE_PATH = "vectorstore"

def load_system():
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    db = FAISS.load_local(
        VECTORSTORE_PATH, 
        embeddings,
        allow_dangerous_deserialization=True
    )
    return db, embeddings


db, _ = load_system()
CHAT_HISTORY_LIMIT = 5  # last 5 Q&A pairs included in context

def answer_question(query, history, similarity_threshold, temperature, debug=False):
    history = history or []
    retriever = db.as_retriever(
        search_type="similarity_score_threshold",
        search_kwargs={"score_threshold": similarity_threshold, "k": 8},
    )
    model_name = os.getenv("MISTRAL_MODEL", "mistral")
    llm = Ollama(model=model_name, temperature=temperature)
    normalized_query = normalize_query(query)
    try:
        docs = retriever.get_relevant_documents(normalized_query)
    except Exception:
        try:
            docs = retriever.invoke(normalized_query)
        except Exception:
            docs = []

    # 2. Build context from retrieved docs (support docs that are dicts or langchain Documents)
    def extract_metadata_and_content(d):
        if isinstance(d, dict):
            md = d.get("metadata", {}) or {}
            content = d.get("page_content") or d.get("content") or ""
        else:
            md = getattr(d, "metadata", {}) or {}
            content = getattr(d, "page_content", "")
        return md, content

    docs_info = [extract_metadata_and_content(d) for d in docs]
    context = "\n\n".join(content for _, content in docs_info)

    # Build conversation context for the prompt (last 5 turns)
    history_text = ""
    if history:
        recent = history[-CHAT_HISTORY_LIMIT:]
        history_text = "Previous conversation:\n" + "\n".join(
            f"User: {q}\nAssistant: {a}" for q, a in recent
        ) + "\n\n"

    # 3. Build the prompt manually
    prompt = f"""
You are a RAG assistant. The user may have made small spelling mistakes; use the corrected question when matching to the context.
Use ONLY the context below to answer the question. If the corrected question is not in the context, use the original question.  
If the answer is not in the context, say "I don't know".
{history_text}

Context:
{context}

Question: {query}
Corrected Question: {normalized_query}

Answer:
"""

    # 4. Call the LLM
    response = llm.invoke(prompt)

    # 5. Collect sources (preserve unique filenames and optional page numbers)
    sources = []
    for metadata, _ in docs_info:
        source_path = metadata.get("source") or metadata.get("file_path") or metadata.get("source_id") or metadata.get("filename") or "unknown"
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

    # If sources_text is empty, print debug info to console for troubleshooting
    if not unique_sources:
        print("DEBUG: No sources were detected for the query. Docs returned:")
        print(f" - docs count: {len(docs)}")
        for i, d in enumerate(docs[:10]):
            if isinstance(d, dict):
                print(f" - doc {i} metadata keys: {list(d.get('metadata', {}).keys())}")
                print(f"   content-snip: {d.get('page_content', '')[:120]!r}")
            else:
                md = getattr(d, 'metadata', {}) or {}
                print(f" - doc {i} metadata keys: {list(md.keys())}")
                print(f"   content-snip: {getattr(d, 'page_content', '')[:120]!r}")

    # 6. Return both the answer and the sources as a formatted string
    sources_text = "\n".join(unique_sources) if unique_sources else "No sources found"
    answer_text = response if isinstance(response, str) else str(response)

    # If debug flag is set, prepare a readable debug panel of metadata keys and snippets
    debug_text_lines = []
    if debug:
        debug_text_lines.append(f"Docs returned: {len(docs)}")
        for i, (md, content) in enumerate(docs_info[:10]):
            md_keys = list(md.keys())
            snippet = (content or "")[:240].replace("\n", " ")
            debug_text_lines.append(f"[{i}] metadata keys: {md_keys}")
            debug_text_lines.append(f"[{i}] snippet: {snippet}")
        # Add a friendly message if no metadata at all
        if not docs_info:
            debug_text_lines.append("No docs returned — try rebuilding the vectorstore with metadata.")
    debug_text = "\n\n".join(debug_text_lines) if debug_text_lines else ""

    new_history = history + [(query, answer_text)]
    return answer_text, sources_text, debug_text, new_history


with gr.Blocks(title="RAG Q&A Chatbot (Mistral)") as demo:
    gr.Markdown("Ask questions about your PDF documents.")
    chat_history = gr.State(value=[])

    with gr.Row():
        query_box = gr.Textbox(label="Question", placeholder="Type your question...")
        debug_check = gr.Checkbox(label="Show Debug Info")

    with gr.Row():
        similarity_slider = gr.Slider(
            minimum=0.0, maximum=1.0, value=0.5, step=0.05,
            label="Similarity score threshold"
        )
        temperature_slider = gr.Slider(
            minimum=0.0, maximum=1.0, value=0.0, step=0.1,
            label="Temperature"
        )

    with gr.Row():
        submit_btn = gr.Button("Submit")
        clear_btn = gr.Button("Clear")

    answer_box = gr.Textbox(lines=8, label="Answer")
    sources_box = gr.Textbox(lines=4, label="Sources")
    debug_box = gr.Textbox(lines=12, label="Debug")

    submit_btn.click(
        fn=answer_question,
        inputs=[query_box, chat_history, similarity_slider, temperature_slider, debug_check],
        outputs=[answer_box, sources_box, debug_box, chat_history],
    )

    def clear_all():
        return "", "", "", [], ""

    clear_btn.click(
        fn=clear_all,
        inputs=[],
        outputs=[answer_box, sources_box, debug_box, chat_history, query_box],
    )

demo.launch()
