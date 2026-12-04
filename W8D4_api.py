import os
from dotenv import load_dotenv
from flask import Flask, jsonify, request
import chromadb

load_dotenv()

app = Flask(__name__)

CHROMA_PATH = "chroma_store"
COLLECTION_NAME = "git_support_kb"
TOP_K = 4
MAX_DISTANCE = 1.30

SUPPORT_PROMPT = """You are a technical support assistant for Git.
Answer ONLY using the provided context chunks.
Rules:
1. Never guess or use facts outside the context chunks.
2. If the context does not clearly answer the question, reply with exactly: NOT_FOUND
3. If you answer, cite the file and page at the end: (Source: <file>, page <page>).
"""


def get_kb_collection():
    if not os.path.exists(CHROMA_PATH):
        raise RuntimeError("Knowledge base index missing. Run build_kb.py first.")
    client = chromadb.PersistentClient(path=CHROMA_PATH)
    return client.get_collection(name=COLLECTION_NAME)


def ask_llm(context: str, question: str) -> str:
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is not configured.")

    from google import genai
    from google.genai import types

    client = genai.Client(api_key=api_key)
    prompt = f"Context:\n{context}\n\nCustomer Question:\n{question}"
    resp = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction=SUPPORT_PROMPT,
            temperature=0.1,
        ),
    )
    out = (resp.text or "").strip()
    if not out:
        raise RuntimeError("Empty response from LLM.")
    return out


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"}), 200


@app.route("/ask", methods=["POST"])
def ask_ticket():
    payload = request.get_json(silent=True) or {}
    question = (payload.get("question") or "").strip()

    if not question:
        return jsonify({
            "status": "error",
            "escalate": True,
            "answer": None,
            "sources": [],
            "error": "Question cannot be empty.",
        }), 400

    try:
        col = get_kb_collection()
        res = col.query(query_texts=[question], n_results=TOP_K)
    except Exception as exc:
        return jsonify({
            "status": "error",
            "escalate": True,
            "answer": None,
            "sources": [],
            "error": f"Retrieval error: {exc}",
        }), 500

    docs = res["documents"][0] if res.get("documents") and res["documents"][0] else []
    metas = res["metadatas"][0] if res.get("metadatas") and res["metadatas"][0] else []
    dists = res["distances"][0] if res.get("distances") and res["distances"][0] else []

    filtered = [
        (d, m) for d, m, dist in zip(docs, metas, dists)
        if dist is None or dist <= MAX_DISTANCE
    ]

    if not filtered:
        return jsonify({
            "status": "not_found",
            "escalate": True,
            "answer": "I am not sure based on our Git documentation. Escalating to a human support agent.",
            "sources": [],
        }), 200

    context_str = "\n\n".join(
        f"[File: {m.get('source', 'unknown')} | Page: {m.get('page', '?')}]\n{d}"
        for d, m in filtered
    )

    sources = []
    seen = set()
    for _, m in filtered:
        key = (m.get("source", "unknown"), m.get("page", "?"))
        if key not in seen:
            seen.add(key)
            sources.append({"file": key[0], "page": key[1]})

    try:
        llm_reply = ask_llm(context_str, question)
    except Exception as exc:
        return jsonify({
            "status": "error",
            "escalate": True,
            "answer": None,
            "sources": [],
            "error": f"LLM unavailable: {exc}",
        }), 503

    if "NOT_FOUND" in llm_reply.upper():
        return jsonify({
            "status": "not_found",
            "escalate": True,
            "answer": "I am not sure based on our Git documentation. Escalating to a human support agent.",
            "sources": [],
        }), 200

    return jsonify({
        "status": "answered",
        "escalate": False,
        "answer": llm_reply,
        "sources": sources,
    }), 200


if __name__ == "__main__":
    port = int(os.getenv("PORT", "5000"))
    app.run(host="0.0.0.0", port=port, debug=False)
