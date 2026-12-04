import os
from dotenv import load_dotenv
from flask import Flask, jsonify, render_template, request
import chromadb

load_dotenv()

app = Flask(__name__)

CHROMA_DIR = "chroma_db"
COLLECTION_NAME = "rag_documents"
TOP_K = 4
MAX_DISTANCE = 1.35

SYSTEM_PROMPT = """You are a careful assistant. Answer strictly from the provided context blocks.
Rules:
1. Rely only on facts explicitly stated in the context blocks.
2. Do not guess or use outside information.
3. If the answer is not in the context, reply with: Not found in the document.
4. End every answer with: (Source: <file_name>, page <page_number>).
"""


def get_collection():
    if not os.path.exists(CHROMA_DIR):
        raise RuntimeError("Index not found. Run build_index.py first.")
    client = chromadb.PersistentClient(path=CHROMA_DIR)
    return client.get_collection(name=COLLECTION_NAME)


def call_llm(context_text: str, question: str) -> str:
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("LLM service unavailable: GEMINI_API_KEY is missing.")

    from google import genai
    from google.genai import types

    client = genai.Client(api_key=api_key)
    prompt = f"Context:\n{context_text}\n\nQuestion:\n{question}"
    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            temperature=0.1,
        ),
    )
    text = (response.text or "").strip()
    if not text:
        raise RuntimeError("LLM returned an empty response.")
    return text


@app.route("/", methods=["GET"])
def home():
    return render_template("index.html")


@app.route("/ask", methods=["POST"])
def ask():
    data = request.get_json(silent=True) or {}
    question = (data.get("question") or "").strip()

    # Error case 1: Empty question
    if not question:
        return jsonify({
            "error": "Please enter a non-empty question.",
            "answer": None,
            "sources": [],
            "status": "error",
        }), 400

    try:
        collection = get_collection()
        query_res = collection.query(query_texts=[question], n_results=TOP_K)
    except Exception as exc:
        return jsonify({
            "error": f"Retrieval failed: {exc}",
            "answer": None,
            "sources": [],
            "status": "error",
        }), 500

    docs = query_res["documents"][0] if query_res.get("documents") and query_res["documents"][0] else []
    metas = query_res["metadatas"][0] if query_res.get("metadatas") and query_res["metadatas"][0] else []
    dists = query_res["distances"][0] if query_res.get("distances") and query_res["distances"][0] else []

    relevant_items = []
    for doc, meta, dist in zip(docs, metas, dists):
        if dist is None or dist <= MAX_DISTANCE:
            relevant_items.append((doc, meta))

    # Error case 2: No relevant chunks found
    if not relevant_items:
        return jsonify({
            "answer": "Not found in the document.",
            "sources": [],
            "status": "not_found",
        }), 200

    context_blocks = [
        f"[Source: {m.get('source', 'unknown')} | Page: {m.get('page', '?')}]\n{d}"
        for d, m in relevant_items
    ]
    context_text = "\n\n".join(context_blocks)

    sources = []
    seen = set()
    for _, m in relevant_items:
        src = m.get("source", "unknown")
        page = m.get("page", "?")
        key = (src, page)
        if key not in seen:
            seen.add(key)
            sources.append({"file": src, "page": page})

    # Error case 3: LLM unreachable or fails
    try:
        answer = call_llm(context_text, question)
    except Exception as exc:
        return jsonify({
            "error": f"LLM could not respond right now: {exc}",
            "answer": None,
            "sources": [],
            "status": "error",
        }), 503

    not_found_markers = ["not found in the document", "مش موجود في المستند"]
    status = "not_found" if any(marker in answer.lower() for marker in not_found_markers) else "answered"

    return jsonify({
        "answer": answer,
        "sources": sources if status == "answered" else [],
        "status": status,
    }), 200


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
