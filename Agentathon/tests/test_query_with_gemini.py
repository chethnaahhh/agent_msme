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


def make_fake_genai(response_text: str):
    class FakeChat:
        @staticmethod
        def create(model, messages, temperature=0.0):
            return SimpleNamespace(last=response_text)

    fake = SimpleNamespace()
    fake.configure = lambda api_key=None: None
    fake.chat = FakeChat()
    return fake


def test_query_endpoint_uses_gemini(monkeypatch):
    # Prepare collection with a doc and stub embeddings
    collection_name = f"gem_{uuid.uuid4().hex}"
    collection = get_or_create_collection(collection_name)
    docs = ["We provide support 24/7."]

    embeddings_module.get_embeddings = lambda texts: [[1.0, 0.0, 0.0] for _ in texts]
    vecs = embeddings_module.get_embeddings(docs)
    collection.add(documents=docs, metadatas=[{"source": "manual.pdf"}], ids=["d0"], embeddings=vecs)

    # Enable Gemini and inject fake client
    os.environ['USE_GEMINI'] = '1'
    os.environ['GOOGLE_API_KEY'] = 'fake'
    monkeypatch.setattr(generation, '_HAS_GENAI', True)
    monkeypatch.setattr(generation, 'genai', make_fake_genai("Gemini final answer."), raising=False)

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
    assert body["answer"] == "Gemini final answer."
    assert body["handoff"] is False
