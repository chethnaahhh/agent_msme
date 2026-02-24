import os
import sys
import uuid

# Ensure repo root is on sys.path for tests
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from app.chroma_client import get_or_create_collection
import app.embeddings as embeddings_module
from app.rag import answer_query


def test_rag_successful_answer():
    collection_name = f"rag_test_{uuid.uuid4().hex}"
    collection = get_or_create_collection(collection_name)

    docs = ["Service: We provide 24/7 support.", "Pricing: The charge is Rs 1000 per month."]

    # stub embeddings so 'Service' doc is a close match to the query
    def fake_get_embeddings(texts):
        vecs = []
        for t in texts:
            if "Service" in t or "support" in t:
                vecs.append([0.0, 0.0, 0.0])
            else:
                vecs.append([1.0, 1.0, 1.0])
        return vecs

    embeddings_module.get_embeddings = fake_get_embeddings

    ids = [f"d{i}" for i in range(len(docs))]
    metas = [{"source": f"doc{i}.txt"} for i in range(len(docs))]
    vecs = embeddings_module.get_embeddings(docs)
    collection.add(documents=docs, metadatas=metas, ids=ids, embeddings=vecs)

    res = answer_query("s1", "u1", "Do you have support?", collection_name=collection_name)
    assert res["retrieved_count"] > 0
    assert res["handoff"] is False
    assert res["confidence"] > 0
    assert "support" in res["answer"].lower() or len(res["sources"])>0


def test_rag_handoff_on_no_docs():
    collection_name = f"rag_empty_{uuid.uuid4().hex}"
    # ensure empty collection exists
    collection = get_or_create_collection(collection_name)

    embeddings_module.get_embeddings = lambda texts: [[0.0]] * len(texts)

    res = answer_query("s2", "u2", "Is there some payment issue?", collection_name=collection_name)
    assert res["retrieved_count"] == 0
    assert res["handoff"] is True
    assert res["handoff_reason"] == "no_retrieval" or res["confidence"] == 0


def test_rag_negative_sentiment_forces_handoff():
    collection_name = f"rag_neg_{uuid.uuid4().hex}"
    collection = get_or_create_collection(collection_name)
    docs = ["We will resolve issues quickly."]

    embeddings_module.get_embeddings = lambda texts: [[0.0]] * len(texts)
    vecs = embeddings_module.get_embeddings(docs)
    collection.add(documents=docs, metadatas=[{"source": "doc.txt"}], ids=["d0"], embeddings=vecs)

    res = answer_query("s3", "u3", "I am very angry and want a refund!", collection_name=collection_name)
    assert res["handoff"] is True
    assert res["handoff_reason"] == "negative_sentiment"
