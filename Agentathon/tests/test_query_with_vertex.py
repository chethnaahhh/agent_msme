import os
import sys
import uuid
from types import SimpleNamespace

# Ensure repo root is on sys.path for tests
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from fastapi.testclient import TestClient
import app.generation as generation
import app.embeddings as embeddings_module
from app.chroma_client import get_or_create_collection
from app.main import app

client = TestClient(app)


class FakePredictions:
    def __init__(self, predictions):
        self.predictions = predictions


class FakeClient:
    def predict(self, endpoint, instances, parameters=None):
        return FakePredictions([{"content": "Vertex final answer."}])


def test_query_endpoint_uses_vertex(monkeypatch):
    collection_name = f"vtx_{uuid.uuid4().hex}"
    collection = get_or_create_collection(collection_name)
    docs = ["We provide support 24/7."]

    embeddings_module.get_embeddings = lambda texts: [[1.0, 0.0, 0.0] for _ in texts]
    vecs = embeddings_module.get_embeddings(docs)
    collection.add(documents=docs, metadatas=[{"source": "manual.pdf"}], ids=["d0"], embeddings=vecs)

    # Enable Vertex and inject fake client
    monkeypatch.setenv('USE_VERTEX', '1')
    monkeypatch.setenv('GOOGLE_CLOUD_PROJECT', 'test-project')
    monkeypatch.setenv('GEMINI_MODEL_RESOURCE', 'projects/test-project/locations/us-central1/models/fake-model')

    monkeypatch.setattr(generation, '_HAS_AIPLATFORM', True)
    fake_gapic = SimpleNamespace()
    fake_gapic.gapic = SimpleNamespace(PredictionServiceClient = lambda: FakeClient())
    monkeypatch.setattr(generation, 'aiplatform', fake_gapic, raising=False)

    payload = {
        "session_id": "s1",
        "user_id": "u1",
        "message": "Do you have support?",
        "channel": "web",
        "collection": collection_name
    }

    r = client.post("/query", json=payload)
    assert r.status_code == 200
    body = r.json()
    assert body["answer"] == "Vertex final answer."
    assert body["handoff"] is False
