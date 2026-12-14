"""PDF ingestion, text chunking, embedding generation, and ChromaDB persistence."""

import os
from pathlib import Path
from typing import Any, Dict, List

import chromadb
from chromadb.utils.embedding_functions import DefaultEmbeddingFunction
from dotenv import load_dotenv
from pypdf import PdfReader

load_dotenv()

DEFAULT_PDF_PATH = Path(__file__).parent / "novapay_global_hr_manual_50p.pdf"
DEFAULT_PERSIST_DIR = Path(__file__).parent / "chroma_db"
DEFAULT_COLLECTION_NAME = "novapay_hr_manual"


def load_pdf(pdf_path: Path = DEFAULT_PDF_PATH) -> List[Dict[str, Any]]:
    """Extract text page-by-page from the given PDF file."""
    reader = PdfReader(str(pdf_path))
    pages: List[Dict[str, Any]] = []
    for idx, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if text:
            pages.append({"page": idx, "text": text})
    return pages


def chunk_text(text: str, chunk_size: int = 900, chunk_overlap: int = 180) -> List[str]:
    """Split text into overlapping chunks without breaking words when possible."""
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")

    chunks: List[str] = []
    start = 0
    text_len = len(text)

    while start < text_len:
        end = min(start + chunk_size, text_len)
        if end < text_len:
            # Prefer breaking at a newline or space near the end of the window
            split_at = text.rfind("\n", start + chunk_size // 2, end)
            if split_at == -1:
                split_at = text.rfind(" ", start + chunk_size // 2, end)
            if split_at != -1:
                end = split_at

        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)

        if end >= text_len:
            break
        start = max(end - chunk_overlap, start + 1)

    return chunks


def chunk_pages(
    pages: List[Dict[str, Any]],
    chunk_size: int = 900,
    chunk_overlap: int = 180,
) -> List[Dict[str, Any]]:
    """Chunk extracted PDF pages while preserving page numbers and chunk IDs."""
    all_chunks: List[Dict[str, Any]] = []
    for page_obj in pages:
        page_num = page_obj["page"]
        for c_idx, text_chunk in enumerate(
            chunk_text(page_obj["text"], chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        ):
            chunk_id = f"p{page_num}_c{c_idx}"
            all_chunks.append(
                {
                    "chunk_id": chunk_id,
                    "page": page_num,
                    "text": text_chunk,
                }
            )
    return all_chunks


def get_embedding_function() -> DefaultEmbeddingFunction:
    """Create the local ONNX embedding function (all-MiniLM-L6-v2) for ChromaDB."""
    return DefaultEmbeddingFunction()


def get_or_create_collection(
    pdf_path: Path = DEFAULT_PDF_PATH,
    persist_dir: Path = DEFAULT_PERSIST_DIR,
    collection_name: str = DEFAULT_COLLECTION_NAME,
    force_reingest: bool = False,
) -> chromadb.Collection:
    """Load persisted ChromaDB collection, or ingest the PDF and persist it."""
    embedding_fn = get_embedding_function()
    client = chromadb.PersistentClient(path=str(persist_dir))

    if force_reingest:
        try:
            client.delete_collection(name=collection_name)
        except Exception:
            pass

    collection = client.get_or_create_collection(
        name=collection_name,
        embedding_function=embedding_fn,
        metadata={"source_pdf": str(pdf_path.name)},
    )

    if collection.count() > 0:
        return collection

    pages = load_pdf(pdf_path)
    chunks = chunk_pages(pages)

    collection.add(
        ids=[c["chunk_id"] for c in chunks],
        documents=[c["text"] for c in chunks],
        metadatas=[{"page": c["page"], "chunk_id": c["chunk_id"]} for c in chunks],
    )
    return collection


if __name__ == "__main__":
    col = get_or_create_collection()
    print(f"ChromaDB ready at '{DEFAULT_PERSIST_DIR}' with {col.count()} chunks.")
