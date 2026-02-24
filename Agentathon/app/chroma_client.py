import os
import chromadb
from chromadb.config import Settings
from .config import CHROMA_PERSIST_DIR

_chroma_client = None


def get_chroma_client():
    global _chroma_client
    if _chroma_client is None:
        os.makedirs(CHROMA_PERSIST_DIR, exist_ok=True)
        try:
            # Preferred: explicit settings for persistence
            _chroma_client = chromadb.Client(Settings(chroma_db_impl="duckdb+parquet", persist_directory=CHROMA_PERSIST_DIR))
        except ValueError:
            # Fallback: construct default client (newer Chroma may require different constructor)
            _chroma_client = chromadb.Client()
    return _chroma_client


def get_or_create_collection(name: str):
    client = get_chroma_client()
    try:
        collection = client.get_collection(name)
    except Exception:
        collection = client.create_collection(name)
    return collection
