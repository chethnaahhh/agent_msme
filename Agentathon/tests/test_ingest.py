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


def create_sample_pdf(path: str, pages: int = 3, lines_per_page: int = 100):
    c = canvas.Canvas(path)
    for p in range(pages):
        for i in range(lines_per_page):
            c.drawString(72, 800 - (i * 8), f"Page {p+1} - line {i+1}: sample text for testing.")
        c.showPage()
    c.save()


def test_ingest_pdf_creates_page_metadata(tmp_path):
    os.makedirs("data", exist_ok=True)
    pdf_path = os.path.join("data", f"test_sample_{uuid.uuid4().hex}.pdf")
    create_sample_pdf(pdf_path, pages=4, lines_per_page=80)

    collection_name = f"test_collection_{uuid.uuid4().hex}"

    # Avoid heavy model downloads in CI by stubbing embeddings
    import app.ingest as ingest_module
    ingest_module.embed_texts = lambda texts: [[0.0] * 8 for _ in texts]

    num_chunks = ingest_pdf_to_chroma(pdf_path, collection_name)
    assert num_chunks > 0

    collection = get_or_create_collection(collection_name)
    res = collection.get(include=["metadatas", "documents"])

    metadatas = res.get("metadatas", [])
    assert len(metadatas) == num_chunks

    # check that every metadata entry has 'source' and 'page'
    for m in metadatas:
        assert "source" in m
        assert "page" in m
        assert isinstance(m["page"], int)
