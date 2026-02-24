import os
import sys
import uuid

# Ensure repo root is on sys.path for tests
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from app.chroma_client import get_or_create_collection
import app.embeddings as embeddings_module


def test_chroma_similarity_with_stubbed_embeddings():
    # Use a fresh collection
    collection_name = f"emb_test_{uuid.uuid4().hex}"
    collection = get_or_create_collection(collection_name)

    # sample docs
    docs = ["apple is a fruit", "banana is yellow", "car is a vehicle"]

    # stub embeddings to produce distinct vectors so similarity is deterministic
    def fake_get_embeddings(texts):
        vecs = []
        for t in texts:
            if "apple" in t:
                vecs.append([1.0, 0.0, 0.0])
            elif "banana" in t:
                vecs.append([0.9, 0.1, 0.0])
            else:
                vecs.append([0.0, 1.0, 0.0])
        return vecs

    embeddings_module.get_embeddings = fake_get_embeddings

    ids = [f"doc_{i}" for i in range(len(docs))]
    metas = [{"source": f"doc{i}.txt"} for i in range(len(docs))]

    vecs = embeddings_module.get_embeddings(docs)
    collection.add(documents=docs, metadatas=metas, ids=ids, embeddings=vecs)

    # Query for 'apple-like' vector and ensure top result is the apple doc
    q = [[1.0, 0.0, 0.0]]
    results = collection.query(query_embeddings=q, n_results=1, include=["documents", "distances"])
    docs_out = results["documents"][0]
    assert docs_out[0].startswith("apple")
