import glob
import os
from dotenv import load_dotenv
from pypdf import PdfReader
import chromadb

load_dotenv()

CHROMA_DIR = "chroma_db"
COLLECTION_NAME = "rag_documents"
CHUNK_SIZE = 500
OVERLAP = 80


def find_pdf(folder: str = ".") -> str:
    pdfs = sorted(glob.glob(os.path.join(folder, "*.pdf")))
    if not pdfs:
        raise FileNotFoundError("No PDF file found in the project directory.")
    return pdfs[0]


def extract_pages(pdf_path: str) -> list[tuple[int, str]]:
    reader = PdfReader(pdf_path)
    pages = []
    for page_num, page in enumerate(reader.pages, start=1):
        cleaned = " ".join((page.extract_text() or "").split())
        if cleaned:
            pages.append((page_num, cleaned))
    if not pages:
        raise ValueError("PDF contains no extractable text.")
    return pages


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
    pdf_path = find_pdf(".")
    source_name = os.path.basename(pdf_path)
    pages = extract_pages(pdf_path)

    ids, documents, metadatas = [], [], []
    idx = 0
    for page_num, text in pages:
        for piece in chunk_text(text):
            ids.append(f"doc_{idx}")
            documents.append(piece)
            metadatas.append({"source": source_name, "page": page_num, "chunk_id": idx})
            idx += 1

    client = chromadb.PersistentClient(path=CHROMA_DIR)
    try:
        client.delete_collection(name=COLLECTION_NAME)
    except Exception:
        pass

    collection = client.create_collection(name=COLLECTION_NAME)
    collection.add(ids=ids, documents=documents, metadatas=metadatas)
    print(f"Indexed {len(documents)} chunks from '{source_name}' into '{CHROMA_DIR}'.")


if __name__ == "__main__":
    main()
