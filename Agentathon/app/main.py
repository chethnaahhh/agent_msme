import os
import time
from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel
from .ingest import ingest_pdf_to_chroma
from .chroma_client import get_or_create_collection
from .config import CHUNK_SIZE
from typing import Optional

app = FastAPI(title="Agentathon MSME Support (Phase 1)")


class QueryRequest(BaseModel):
    session_id: str
    user_id: str
    message: str
    channel: Optional[str] = "web"
    collection: Optional[str] = "default"
    metadata: Optional[dict] = {}


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.post("/ingest")
async def ingest(file: UploadFile = File(...), collection: str = "default"):
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF uploads are supported in this endpoint")

    save_path = os.path.join("data", file.filename)
    with open(save_path, "wb") as f:
        content = await file.read()
        f.write(content)

    num_chunks = ingest_pdf_to_chroma(save_path, collection)
    return {"status": "ingested", "file": file.filename, "chunks": num_chunks}


@app.post("/admin/reindex")
async def admin_reindex(collection: str = "default", data_dir: str = "data"):
    """Reindex all PDFs in `data_dir` into `collection`.

    WARNING: this will delete and recreate the Chroma collection with the given name.
    """
    client = get_or_create_collection(collection)._client  # type: ignore
    try:
        # Try client-level delete if available
        client.delete_collection(collection)
    except Exception:
        # Fallback: remove persistence folder (dangerous when multiple collections exist)
        persist_dir = os.getenv("CHROMA_PERSIST_DIR", "./chroma_db")
        import shutil
        shutil.rmtree(persist_dir, ignore_errors=True)

    # Recreate and ingest
    created = 0
    for fname in os.listdir(data_dir):
        if fname.lower().endswith(".pdf"):
            path = os.path.join(data_dir, fname)
            created += ingest_pdf_to_chroma(path, collection)

    return {"status": "reindexed", "collection": collection, "chunks": created}


from .errors import EmbeddingDimensionMismatch


@app.post("/query")
async def query(req: QueryRequest):
    from .rag import answer_query

    start = time.time()
    try:
        collection_name = req.collection or "default"
        result = answer_query(req.session_id, req.user_id, req.message, collection_name=collection_name, msme_name=req.metadata.get('msme_name') if req.metadata else "Your Company")
    except EmbeddingDimensionMismatch as e:
        # Provide actionable guidance to the operator
        raise HTTPException(status_code=409, detail={
            "error": "embedding_dimension_mismatch",
            "message": "The embedding vector size used for queries does not match the collection. Reindex the collection using current embedding model.",
            "details": str(e),
            "action": "Call POST /admin/reindex?collection=<name> to rebuild the collection from files in ./data, or remove ./chroma_db to recreate collections."
        })

    latency_ms = int((time.time() - start) * 1000)
    result["latency_ms"] = latency_ms
    return result
