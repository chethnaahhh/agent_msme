import os
import sys
import uuid
from reportlab.pdfgen import canvas

# Ensure repo root is on sys.path for tests
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from app.ingest import ingest_pdf_to_chroma
from app.chroma_client import get_or_create_collection
import app.embeddings as embeddings_module


def create_two_page_pdf(path: str):
    c = canvas.Canvas(path)
    # Page 1: apple
    for i in range(50):
        c.drawString(72, 800 - (i * 10), f"apple content line {i}")
    c.showPage()
    # Page 2: banana
    for i in range(50):
        c.drawString(72, 800 - (i * 10), f"banana content line {i}")
    c.showPage()
    c.save()


def test_ingest_with_stubbed_embeddings_and_query(tmp_path):
    os.makedirs("data", exist_ok=True)
    pdf_path = os.path.join("data", f"test_sample_{uuid.uuid4().hex}.pdf")
    create_two_page_pdf(pdf_path)

    collection_name = f"ingest_int_{uuid.uuid4().hex}"

    # stub the embeddings provider to produce predictable vectors
    def fake_get_embeddings(texts):
        vecs = []
        for t in texts:
            if "apple" in t:
                vecs.append([1.0, 0.0])
            elif "banana" in t:
                vecs.append([0.0, 1.0])
            else:
                vecs.append([0.0, 0.0])
        return vecs

    embeddings_module.get_embeddings = fake_get_embeddings

    num_chunks = ingest_pdf_to_chroma(pdf_path, collection_name)
    assert num_chunks > 0

    collection = get_or_create_collection(collection_name)

    # Query for apple-like vector and verify apple chunk is returned
    q = [[1.0, 0.0]]
    results = collection.query(query_embeddings=q, n_results=1, include=["documents", "metadatas", "distances"])
    docs_out = results["documents"][0]
    metas_out = results["metadatas"][0]

    assert len(docs_out) == 1
    assert "apple" in docs_out[0] or metas_out[0].get("page") == 1
