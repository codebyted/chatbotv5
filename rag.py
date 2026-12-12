"""Retrieval pipeline for the AIU Handbook chatbot.

PDF -> pages -> overlapping chunks -> OpenAI embeddings -> Chroma collection,
then retrieval of the closest chunks and an answer from the chat model.
Nothing here depends on Streamlit, so it can be tested on its own.
"""

import hashlib
import io
import uuid
from typing import Dict, List, Optional, Tuple

from pypdf import PdfReader

# OCR tools (optional, install pdf2image & pytesseract and system-level tesseract)
try:
    from pdf2image import convert_from_bytes
    import pytesseract
    OCR_AVAILABLE = True
except Exception:
    OCR_AVAILABLE = False

DEFAULT_EMBED_MODEL = "text-embedding-3-small"
DEFAULT_CHAT_MODEL = "gpt-4o-mini"   # change if you have other access
CHROMA_DIR_DEFAULT = "chroma_db"


# ---------------------------
# PDF extraction & OCR fallback
# ---------------------------
def extract_text_with_ocr(pdf_bytes: bytes) -> List[str]:
    if not OCR_AVAILABLE:
        return []
    return [pytesseract.image_to_string(img).strip() for img in convert_from_bytes(pdf_bytes)]


def pdf_to_pages(pdf_bytes: bytes) -> List[str]:
    reader = PdfReader(io.BytesIO(pdf_bytes))
    pages = [(p.extract_text() or "").strip() for p in reader.pages]

    # If almost-empty pages -> try OCR
    if all(len(p) < 20 for p in pages):
        ocr_text = extract_text_with_ocr(pdf_bytes)
        if ocr_text:
            return ocr_text
    return pages


# ---------------------------
# Chunking
# ---------------------------
def chunk_text(text: str, chunk_size: int = 1000, overlap: int = 200) -> List[str]:
    """Split text into chunks of chunk_size characters, each sharing `overlap`
    characters with the one before."""
    text = " ".join(text.split())
    if not text:
        return []
    # Always move forward, even if overlap >= chunk_size
    step = max(1, chunk_size - overlap)
    chunks = []
    start = 0
    while True:
        chunks.append(text[start:start + chunk_size])
        if start + chunk_size >= len(text):
            return chunks
        start += step


def pages_to_chunks(pages: List[str], chunk_size: int = 1000, overlap: int = 200) -> Tuple[List[str], List[Dict]]:
    all_chunks = []
    metadatas = []
    for page_idx, page_text in enumerate(pages, start=1):
        for idx, ch in enumerate(chunk_text(page_text, chunk_size=chunk_size, overlap=overlap)):
            all_chunks.append(ch)
            metadatas.append({"page": page_idx, "chunk_index": idx, "source": f"page_{page_idx}"})
    return all_chunks, metadatas


# ---------------------------
# OpenAI embeddings (batched)
# ---------------------------
def get_embeddings_batch(client, texts: List[str], model: str) -> List[List[float]]:
    vectors = []
    batch_size = 256
    for i in range(0, len(texts), batch_size):
        resp = client.embeddings.create(input=texts[i:i + batch_size], model=model)
        vectors.extend(item.embedding for item in resp.data)
    return vectors


# ---------------------------
# Chroma index
# ---------------------------
def collection_name_for(pdf_bytes: bytes, embed_model: str, chunk_size: int, overlap: int) -> str:
    """The same PDF with the same settings always maps to the same collection,
    so an index that is already on disk is reused instead of paid for again.
    Only characters Chroma accepts in a collection name are used."""
    digest = hashlib.sha256(pdf_bytes).hexdigest()[:16]
    return f"doc_{digest}_{chunk_size}_{overlap}_{embed_model}"


def build_index(chroma, openai_client, pdf_bytes: bytes,
                embed_model: str = DEFAULT_EMBED_MODEL,
                chunk_size: int = 1000, overlap: int = 200) -> Dict:
    """Index a PDF into a Chroma collection and describe the result.

    Returns {"error": ...} when no text can be read from the PDF.
    """
    name = collection_name_for(pdf_bytes, embed_model, chunk_size, overlap)
    existing = get_collection_or_none(chroma, name)
    if existing is not None and existing.count() > 0:
        return {"collection_name": name, "chunks": existing.count(), "reused": True}

    pages = pdf_to_pages(pdf_bytes)
    if not any(pages):
        hint = "" if OCR_AVAILABLE else " For scanned PDFs, install pdf2image and pytesseract for OCR."
        return {"error": "No text extracted from PDF." + hint}

    texts, metadatas = pages_to_chunks(pages, chunk_size=chunk_size, overlap=overlap)
    embeddings = get_embeddings_batch(openai_client, texts, model=embed_model)

    if existing is not None:
        chroma.delete_collection(name)
    # Cosine distance, so 1 - distance is the cosine similarity of the match
    collection = chroma.create_collection(name=name, metadata={"hnsw:space": "cosine"})
    try:
        collection.add(ids=[str(uuid.uuid4()) for _ in texts], documents=texts,
                       metadatas=metadatas, embeddings=embeddings)
    except Exception:
        chroma.delete_collection(name)  # never leave a half-built index to be reused
        raise
    return {"collection_name": name, "pages_count": len(pages), "chunks": len(texts), "reused": False}


def get_collection_or_none(chroma, name: str):
    try:
        return chroma.get_collection(name)
    except Exception:  # does not exist (the exception type differs between Chroma versions)
        return None


# ---------------------------
# Retrieval & LLM answering
# ---------------------------
def retrieve_docs(chroma, openai_client, collection_name: str, query: str, n_results: int, embed_model: str) -> List[Dict]:
    q_emb = openai_client.embeddings.create(input=[query], model=embed_model).data[0].embedding
    coll = chroma.get_collection(collection_name)
    results = coll.query(query_embeddings=[q_emb], n_results=n_results, include=["documents", "metadatas", "distances"])
    return [
        {"document": doc, "metadata": meta, "distance": dist}
        for doc, meta, dist in zip(results["documents"][0], results["metadatas"][0], results["distances"][0])
    ]


def confidence(docs: List[Dict]) -> Optional[float]:
    """Cosine similarity of the best match (1 = strong match), or None."""
    if docs and docs[0].get("distance") is not None:
        return max(0.0, 1 - docs[0]["distance"])
    return None


def build_system_prompt(handbook_mode: bool = True, exam_mode: bool = True) -> str:
    base = (
        "You are a concise, exam-style assistant for the AIU Student Handbook (July 2022). "
        "Answer using the provided context chunks. If the answer is present in sources, cite pages like [page X]. "
        "If not found, say 'Not found in the handbook' and suggest next steps (who to contact)."
    )
    if exam_mode:
        base += " Keep answers short: 3–5 bullet points, simple English suitable for an exam answer."
    if handbook_mode:
        base += " Prefer wording that matches the Handbook tone and cite the handbook when possible."
    # persona reminder
    base += " Act as a friendly student adviser: warm, helpful, and concise."
    return base


def answer_with_context(openai_client, openai_model: str, query: str, retrieved_docs: List[Dict],
                        chat_history: List[Tuple[str, str]], exam_mode: bool) -> str:
    context_texts = [f"[page {d['metadata'].get('page')}] {d['document'][:700]}" for d in retrieved_docs]
    user_context = "\n\n===\n\n".join(context_texts)

    messages = [{"role": "system", "content": build_system_prompt(handbook_mode=True, exam_mode=exam_mode)}]
    for u, a in chat_history[-6:]:
        messages.append({"role": "user", "content": u})
        messages.append({"role": "assistant", "content": a})
    messages.append({"role": "user", "content": f"CONTEXT:\n{user_context}\n\nQUESTION: {query}"})

    resp = openai_client.chat.completions.create(
        model=openai_model,
        messages=messages,
        temperature=0.0,
        max_completion_tokens=512,
    )
    return resp.choices[0].message.content
