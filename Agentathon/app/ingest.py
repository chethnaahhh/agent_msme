import os
from typing import List, Dict
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
from .chroma_client import get_or_create_collection
from .config import CHUNK_SIZE, CHUNK_OVERLAP, EMBEDDING_MODEL_NAME

_embedding_model = None


def get_embedding_model():
    global _embedding_model
    if _embedding_model is None:
        _embedding_model = SentenceTransformer(EMBEDDING_MODEL_NAME)
    return _embedding_model


def extract_pages_from_pdf(path: str) -> List[str]:
    """Return list of page texts (index 0 = first page)."""
    reader = PdfReader(path)
    pages = []
    for page in reader.pages:
        text = page.extract_text() or ""
        pages.append(text)
    return pages


def chunk_text(text: str) -> List[str]:
    """Chunk text into size CHUNK_SIZE with CHUNK_OVERLAP.

    Prefer langchain's RecursiveCharacterTextSplitter if available, otherwise
    use a simple fallback splitter that slices characters with overlap.
    """
    try:
        from langchain.text_splitter import RecursiveCharacterTextSplitter
        splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
        return splitter.split_text(text)
    except Exception:
        # Fallback: naive char slicing with overlap
        if not text:
            return []
        chunks = []
        start = 0
        length = len(text)
        while start < length:
            end = start + CHUNK_SIZE
            chunk = text[start:end]
            chunks.append(chunk)
            if end >= length:
                break
            start = end - CHUNK_OVERLAP
        return chunks


from .embeddings import get_embeddings


def embed_texts(texts: List[str]) -> List[List[float]]:
    """Wrapper for the pluggable embeddings provider (local or Vertex)."""
    return get_embeddings(texts)


def ingest_pdf_to_chroma(file_path: str, collection_name: str):
    """Ingest a PDF into Chroma, chunking per page and storing page metadata."""
    pages = extract_pages_from_pdf(file_path)

    all_chunks: List[str] = []
    all_metadatas: List[Dict] = []

    for page_idx, page_text in enumerate(pages, start=1):
        # chunk each page separately so we can capture page-level metadata
        page_chunks = chunk_text(page_text)
        for i, c in enumerate(page_chunks):
            all_chunks.append(c)
            all_metadatas.append({
                "source": os.path.basename(file_path),
                "page": page_idx,
                "page_chunk_index": i
            })

    if not all_chunks:
        return 0

    embeddings = embed_texts(all_chunks)

    collection = get_or_create_collection(collection_name)

    ids = [f"{os.path.basename(file_path)}_{i}" for i in range(len(all_chunks))]

    # Upsert docs into collection
    collection.add(documents=all_chunks, metadatas=all_metadatas, ids=ids, embeddings=embeddings)

    return len(all_chunks)
