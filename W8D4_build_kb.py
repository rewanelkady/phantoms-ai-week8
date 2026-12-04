import glob
import os
from dotenv import load_dotenv
from pypdf import PdfReader
import chromadb

load_dotenv()

KB_DIR = "kb_docs"
CHROMA_PATH = "chroma_store"
COLLECTION_NAME = "git_support_kb"
CHUNK_SIZE = 550
OVERLAP = 90


def load_kb_documents(folder: str = KB_DIR) -> list[tuple[str, int, str]]:
    if not os.path.isdir(folder):
        raise FileNotFoundError(f"Create '{folder}' and add 8-15 Git documentation files/pages.")

    records = []
    files = sorted(glob.glob(os.path.join(folder, "*")))
    for path in files:
        if not os.path.isfile(path):
            continue
        fname = os.path.basename(path)
        ext = os.path.splitext(fname)[1].lower()

        if ext == ".pdf":
            reader = PdfReader(path)
            for p_idx, page in enumerate(reader.pages, start=1):
                txt = " ".join((page.extract_text() or "").split())
                if txt:
                    records.append((fname, p_idx, txt))
        elif ext in (".txt", ".md"):
            with open(path, "r", encoding="utf-8", errors="ignore") as f:
                txt = " ".join(f.read().split())
                if txt:
                    records.append((fname, 1, txt))

    if not records:
        raise ValueError("No readable text found in kb_docs/.")
    return records


def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = OVERLAP) -> list[str]:
    chunks = []
    start = 0
    step = max(chunk_size - overlap, 1)
    while start < len(text):
        end = min(start + chunk_size, len(text))
        part = text[start:end].strip()
        if part:
            chunks.append(part)
        if end >= len(text):
            break
        start += step
    return chunks


def main():
    docs_data = load_kb_documents()
    ids, documents, metadatas = [], [], []
    c_id = 0

    for fname, page_num, text in docs_data:
        for piece in chunk_text(text):
            ids.append(f"kb_{c_id}")
            documents.append(piece)
            metadatas.append({"source": fname, "page": page_num, "chunk_id": c_id})
            c_id += 1

    client = chromadb.PersistentClient(path=CHROMA_PATH)
    try:
        client.delete_collection(name=COLLECTION_NAME)
    except Exception:
        pass

    col = client.create_collection(name=COLLECTION_NAME)
    col.add(ids=ids, documents=documents, metadatas=metas)
    print(f"Indexed {len(documents)} chunks across {len(docs_data)} pages/files into '{CHROMA_PATH}'.")


if __name__ == "__main__":
    main()
