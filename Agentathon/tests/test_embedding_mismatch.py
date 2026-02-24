import os
import sys
import uuid
from fastapi.testclient import TestClient

# Ensure repo root is on sys.path for tests
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from app.main import app
from app.chroma_client import get_or_create_collection
import app.embeddings as embeddings_module

client = TestClient(app)


def test_query_returns_409_on_dimension_mismatch():
    collection_name = f"mismatch_{uuid.uuid4().hex}"
    collection = get_or_create_collection(collection_name)

    # Insert a doc with tiny embedding dim (length 3)
    collection.add(documents=["short vector doc"], metadatas=[{"source": "d.txt"}], ids=["d0"], embeddings=[[0.0, 0.0, 0.0]])

    # Stub embeddings to return a 384-dim vector for queries (mismatch)
    embeddings_module.get_embeddings = lambda texts: [[0.0]*384 for _ in texts]

    payload = {
        "session_id": "s",
        "user_id": "u",
        "message": "Is there support?",
        "channel": "web",
        "collection": collection_name
    }

    r = client.post("/query", json=payload)
    assert r.status_code == 409
    body = r.json()
    assert body.get("detail") and body["detail"]["error"] == "embedding_dimension_mismatch"
