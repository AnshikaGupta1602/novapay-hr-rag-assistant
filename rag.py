"""RAG query pipeline for the NovaPay Global HR, Compensation & Benefits Policy Assistant."""

import json
import os
from typing import Any, Dict, List

from dotenv import load_dotenv
from google import genai
from google.genai import types

from ingest import get_or_create_collection

load_dotenv()

SYSTEM_PROMPT = """You are the NovaPay Global HR, Compensation & Benefits Policy Assistant.
Answer the user's question using ONLY the provided context excerpts from novapay_global_hr_manual_50p.pdf.

Rules:
1. Strict Grounding: Use ONLY facts explicitly stated in the provided context excerpts. Do NOT use external knowledge, assumptions, or extrapolations. Copy exact numbers, units (e.g., months vs. weeks), and terms accurately from the context.
2. Not Found Handling: If the answer is not available in the provided context excerpts, set "answer" to "[not found]" and "used_chunk_ids" to [].
3. Source References: List only the chunk_ids from the provided context that directly support your answer in "used_chunk_ids".
4. Output Format: Return valid JSON with exactly two keys:
   {"answer": "<string>", "used_chunk_ids": ["<chunk_id>", ...]}
"""

_collection = None


def _get_collection():
    """Return a cached handle to the persisted ChromaDB collection."""
    global _collection
    if _collection is None:
        _collection = get_or_create_collection()
    return _collection


def _get_genai_client() -> genai.Client:
    """Create a Gemini client using the configured API key."""
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "GEMINI_API_KEY is not set. Add it to your .env file or environment variables."
        )
    return genai.Client(api_key=api_key)


def retrieve_chunks(question: str, top_k: int = 6) -> List[Dict[str, Any]]:
    """Retrieve the top-k most relevant chunks from ChromaDB."""
    collection = _get_collection()
    results = collection.query(
        query_texts=[question],
        n_results=top_k,
        include=["documents", "metadatas", "distances"],
    )

    documents = results.get("documents", [[]])[0]
    metadatas = results.get("metadatas", [[]])[0]
    distances = results.get("distances", [[]])[0]

    chunks: List[Dict[str, Any]] = []
    for doc, meta, dist in zip(documents, metadatas, distances):
        chunks.append(
            {
                "chunk_id": meta["chunk_id"],
                "page": meta["page"],
                "text": doc,
                "distance": dist,
            }
        )
    return chunks


def answer(question: str) -> dict:
    """Returns {"answer": <str>, "sources": [<page_or_chunk_id>, ...]}"""
    chunks = retrieve_chunks(question, top_k=6)
    if not chunks:
        return {"answer": "[not found]", "sources": []}

    context_blocks = []
    chunk_lookup: Dict[str, int] = {}
    for ch in chunks:
        chunk_lookup[ch["chunk_id"]] = ch["page"]
        context_blocks.append(
            f"[Page {ch['page']} | Chunk {ch['chunk_id']}]\n{ch['text']}"
        )
    context_text = "\n\n---\n\n".join(context_blocks)

    client = _get_genai_client()
    model_name = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")

    response = client.models.generate_content(
        model=model_name,
        contents=f"Context:\n{context_text}\n\nQuestion: {question}",
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            temperature=0.0,
            response_mime_type="application/json",
        ),
    )

    parts = response.candidates[0].content.parts if response.candidates else []
    raw_text = "".join(p.text for p in parts if getattr(p, "text", None)).strip()
    try:
        parsed = json.loads(raw_text)
    except json.JSONDecodeError:
        if "[not found]" in raw_text.lower():
            return {"answer": "[not found]", "sources": []}
        return {"answer": raw_text, "sources": []}

    ans_text = str(parsed.get("answer", "")).strip()
    if not ans_text or ans_text == "[not found]":
        return {"answer": "[not found]", "sources": []}

    used_ids = parsed.get("used_chunk_ids", [])
    sources: List[str] = []
    seen = set()
    for cid in used_ids:
        if cid in chunk_lookup and cid not in seen:
            seen.add(cid)
            sources.append(f"Page {chunk_lookup[cid]} ({cid})")

    if not sources:
        return {"answer": "[not found]", "sources": []}

    return {"answer": ans_text, "sources": sources}
