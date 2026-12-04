import glob
import json
import os
import chromadb
from pypdf import PdfReader

DATASET_PATH = "golden_dataset.json"
REPORT_PATH = "eval_results.json"

PIPELINE_VERSIONS = [
    {
        "name": "v1_chunk400_k3",
        "chunk_size": 400,
        "overlap": 60,
        "top_k": 3,
    },
    {
        "name": "v2_chunk700_k6",
        "chunk_size": 700,
        "overlap": 120,
        "top_k": 6,
    },
]

RAG_SYSTEM_PROMPT = """You are a careful assistant. Answer strictly from the provided context.
If the answer is not explicitly in the context, reply with: "Not found in the document."
Do not guess or use outside knowledge."""

JUDGE_SYSTEM_PROMPT = """You are a strict RAG evaluator. Return ONLY valid JSON with keys:
{"correctness": "correct" | "partial" | "incorrect", "faithful": true | false, "reason": "short note"}
- "correctness" compares the model answer against expected_answer (or checks proper refusal if expected_answer says "Not found in the document.").
- "faithful" is true only if every claim in the answer is supported by the context without fabrication."""


def find_pdf() -> str:
    pdfs = sorted(glob.glob("*.pdf"))
    if not pdfs:
        raise FileNotFoundError("Place a PDF file in the project folder before running evaluation.")
    return pdfs[0]


def load_pages(pdf_path: str) -> list[tuple[int, str]]:
    reader = PdfReader(pdf_path)
    pages = []
    for idx, page in enumerate(reader.pages, start=1):
        cleaned = " ".join((page.extract_text() or "").split())
        if cleaned:
            pages.append((idx, cleaned))
    return pages


def chunk_pages(pages: list[tuple[int, str]], chunk_size: int, overlap: int):
    ids, docs, metas = [], [], []
    step = max(chunk_size - overlap, 1)
    c_id = 0
    for page_num, text in pages:
        start = 0
        while start < len(text):
            end = min(start + chunk_size, len(text))
            part = text[start:end].strip()
            if part:
                ids.append(f"c_{c_id}")
                docs.append(part)
                metas.append({"page": page_num, "chunk_id": c_id})
                c_id += 1
            if end >= len(text):
                break
            start += step
    return ids, docs, metas


def call_gemini(system_instruction: str, prompt: str, temperature: float = 0.1) -> str:
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        return ""
    try:
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=api_key)
        resp = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=system_instruction,
                temperature=temperature,
            ),
        )
        return (resp.text or "").strip()
    except Exception as exc:
        return f"[ERROR]: {exc}"


def llm_judge(question: str, expected: str, context: str, answer: str) -> dict:
    if not os.getenv("GEMINI_API_KEY", "").strip() or answer.startswith("[ERROR]"):
        return {"correctness": "unjudged", "faithful": None, "reason": "No API key or LLM error"}

    prompt = (
        f"Question: {question}\n"
        f"Expected Answer: {expected}\n"
        f"Context:\n{context}\n\n"
        f"Model Answer: {answer}"
    )
    raw = call_gemini(JUDGE_SYSTEM_PROMPT, prompt, temperature=0.0)
    cleaned = raw.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    try:
        return json.loads(cleaned)
    except Exception:
        return {"correctness": "unjudged", "faithful": None, "reason": f"Parse error: {raw[:120]}"}


def is_idk_answer(answer: str) -> bool:
    low = answer.lower()
    markers = ["not found in the document", "مش موجود في المستند", "i don't know", "لا أعرف"]
    return any(m in low for m in markers)


def evaluate_version(pages: list[tuple[int, str]], dataset: list[dict], cfg: dict) -> dict:
    client = chromadb.Client()
    col_name = f"eval_{cfg['name']}"
    try:
        client.delete_collection(name=col_name)
    except Exception:
        pass
    col = client.create_collection(name=col_name)

    ids, docs, metas = chunk_pages(pages, cfg["chunk_size"], cfg["overlap"])
    col.add(ids=ids, documents=docs, metadatas=metas)

    answerable_total = 0
    retrieval_hits = 0
    idk_total = 0
    idk_correct = 0
    llm_correct = 0
    llm_faithful = 0
    llm_judged_count = 0

    item_results = []
    for item in dataset:
        q = item["question"]
        cat = item["category"]
        exp_page = item.get("expected_page")
        exp_ans = item.get("expected_answer", "")

        res = col.query(query_texts=[q], n_results=cfg["top_k"])
        r_docs = res["documents"][0] if res.get("documents") and res["documents"][0] else []
        r_metas = res["metadatas"][0] if res.get("metadatas") and res["metadatas"][0] else []
        retrieved_pages = [m.get("page") for m in r_metas]

        hit = None
        if cat != "unanswerable" and exp_page is not None:
            answerable_total += 1
            hit = exp_page in retrieved_pages
            if hit:
                retrieval_hits += 1

        ctx = "\n\n".join(f"[Page {m.get('page')}]\n{d}" for d, m in zip(r_docs, r_metas))
        rag_prompt = f"Context:\n{ctx}\n\nQuestion:\n{q}"
        answer = call_gemini(RAG_SYSTEM_PROMPT, rag_prompt, temperature=0.1)
        if not answer:
            answer = "[NO_API_KEY]"

        if cat == "unanswerable":
            idk_total += 1
            if is_idk_answer(answer):
                idk_correct += 1

        judge = llm_judge(q, exp_ans, ctx, answer)
        if judge.get("correctness") in ("correct", "partial", "incorrect"):
            llm_judged_count += 1
            if judge["correctness"] == "correct":
                llm_correct += 1
            if judge.get("faithful") is True:
                llm_faithful += 1

        item_results.append(
            {
                "id": item["id"],
                "category": cat,
                "question": q,
                "expected_page": exp_page,
                "retrieved_pages": retrieved_pages,
                "retrieval_hit": hit,
                "answer": answer,
                "manual_label": "",  # Fill manually: correct / partial / incorrect
                "llm_judge": judge,
            }
        )

    hit_rate = round(retrieval_hits / answerable_total, 3) if answerable_total else 0.0
    idk_rate = round(idk_correct / idk_total, 3) if idk_total else 0.0
    llm_acc = round(llm_correct / llm_judged_count, 3) if llm_judged_count else None
    faith_rate = round(llm_faithful / llm_judged_count, 3) if llm_judged_count else None

    worst_candidates = [
        r for r in item_results
        if r["retrieval_hit"] is False or r["llm_judge"].get("correctness") in ("incorrect", "partial")
    ][:3]

    return {
        "version": cfg["name"],
        "config": cfg,
        "metrics": {
            "retrieval_hit_rate": hit_rate,
            "idk_accuracy": idk_rate,
            "llm_judge_correct_rate": llm_acc,
            "llm_faithfulness_rate": faith_rate,
        },
        "worst_3_examples": worst_candidates,
        "items": item_results,
    }


def main():
    pdf_path = find_pdf()
    pages = load_pages(pdf_path)
    with open(DATASET_PATH, "r", encoding="utf-8") as f:
        dataset = json.load(f)

    summary = []
    full_output = []
    for cfg in PIPELINE_VERSIONS:
        out = evaluate_version(pages, dataset, cfg)
        full_output.append(out)
        summary.append({"version": out["version"], **out["metrics"]})

    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(full_output, f, ensure_ascii=False, indent=2)

    print("Summary Metrics:")
    print(json.dumps(summary, indent=2))
    print(f"\nSaved detailed results to {REPORT_PATH}")


if __name__ == "__main__":
    main()
