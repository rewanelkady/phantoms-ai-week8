import json
import os
from dotenv import load_dotenv
import chromadb
from build_kb import load_kb_documents, chunk_text
from api import SUPPORT_PROMPT, ask_llm

load_dotenv()

EXPERIMENTS = [
    {"name": "baseline_c550_o90_k3", "chunk_size": 550, "overlap": 90, "top_k": 3},
    {"name": "improved_c650_o140_k6", "chunk_size": 650, "overlap": 140, "top_k": 6},
]

JUDGE_PROMPT = """Evaluate the RAG answer strictly against the expected answer and retrieved context.
Return ONLY valid JSON:
{"verdict": "correct" | "partial" | "incorrect", "faithful": true | false, "reason": "brief explanation"}"""


def judge_answer(question: str, expected: str, context: str, answer: str) -> dict:
    if not os.getenv("GEMINI_API_KEY", "").strip() or answer.startswith("["):
        return {"verdict": "unjudged", "faithful": None, "reason": "No API key"}
    prompt = (
        f"Question: {question}\n"
        f"Expected: {expected}\n"
        f"Context:\n{context}\n\n"
        f"Actual Answer: {answer}"
    )
    raw = ask_llm(JUDGE_PROMPT, prompt)
    cleaned = raw.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    try:
        return json.loads(cleaned)
    except Exception:
        return {"verdict": "unjudged", "faithful": None, "reason": raw[:100]}


def run_eval(docs_data, dataset, cfg):
    client = chromadb.Client()
    col_name = f"bench_{cfg['name']}"
    try:
        client.delete_collection(name=col_name)
    except Exception:
        pass
    col = client.create_collection(name=col_name)

    ids, documents, metas = [], [], []
    idx = 0
    for fname, page_num, text in docs_data:
        for piece in chunk_text(text, cfg["chunk_size"], cfg["overlap"]):
            ids.append(f"d_{idx}")
            documents.append(piece)
            metas.append({"source": fname, "page": page_num})
            idx += 1
    col.add(ids=ids, documents=documents, metadatas=metas)

    ans_total = 0
    hits = 0
    idk_total = 0
    idk_pass = 0
    verdicts = {"correct": 0, "partial": 0, "incorrect": 0, "unjudged": 0}
    faithful_true = 0
    faithful_total = 0

    details = []
    for item in dataset:
        q = item["question"]
        cat = item["category"]
        exp_page = item.get("expected_page")
        exp_ans = item.get("expected_answer", "")

        res = col.query(query_texts=[q], n_results=cfg["top_k"])
        r_docs = res["documents"][0] if res.get("documents") and res["documents"][0] else []
        r_metas = res["metadatas"][0] if res.get("metadatas") and res["metadatas"][0] else []
        pages_found = [m.get("page") for m in r_metas]

        hit = None
        if cat != "unanswerable" and exp_page is not None:
            ans_total += 1
            hit = exp_page in pages_found
            if hit:
                hits += 1

        ctx = "\n\n".join(f"[{m.get('source')} p.{m.get('page')}]\n{d}" for d, m in zip(r_docs, r_metas))
        try:
            ans = ask_llm(ctx, q) if ctx else "NOT_FOUND"
        except Exception as exc:
            ans = f"[ERROR: {exc}]"

        if cat == "unanswerable":
            idk_total += 1
            if "NOT_FOUND" in ans.upper() or "not sure" in ans.lower():
                idk_pass += 1

        j = judge_answer(q, exp_ans, ctx, ans)
        v = j.get("verdict", "unjudged")
        if v not in verdicts:
            v = "unjudged"
        verdicts[v] += 1
        if isinstance(j.get("faithful"), bool):
            faithful_total += 1
            if j["faithful"]:
                faithful_true += 1

        details.append({
            "id": item["id"],
            "category": cat,
            "question": q,
            "expected_page": exp_page,
            "retrieved_pages": pages_found,
            "retrieval_hit": hit,
            "answer": ans,
            "judge": j,
        })

    worst_3 = [
        d for d in details
        if d["retrieval_hit"] is False or d["judge"].get("verdict") in ("incorrect", "partial")
    ][:3]

    return {
        "experiment": cfg["name"],
        "config": cfg,
        "metrics": {
            "hit_rate": round(hits / ans_total, 3) if ans_total else 0.0,
            "idk_rate": round(idk_pass / idk_total, 3) if idk_total else 0.0,
            "correct_rate": round(verdicts["correct"] / len(dataset), 3) if dataset else 0.0,
            "faithfulness_rate": round(faithful_true / faithful_total, 3) if faithful_total else None,
            "verdict_counts": verdicts,
        },
        "worst_3": worst_3,
        "results": details,
    }


def main():
    docs_data = load_kb_documents()
    with open("golden_dataset.json", "r", encoding="utf-8") as f:
        dataset = json.load(f)

    all_runs = [run_eval(docs_data, dataset, cfg) for cfg in EXPERIMENTS]
    with open("eval_output.json", "w", encoding="utf-8") as f:
        json.dump(all_runs, f, ensure_ascii=False, indent=2)

    for r in all_runs:
        print(f"=== {r['experiment']} ===")
        print(json.dumps(r["metrics"], indent=2))
    print("\nSaved full evaluation to eval_output.json")


if __name__ == "__main__":
    main()
