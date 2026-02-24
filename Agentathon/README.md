# Agentathon — MSME Support Agent (Phase 1)

This repo contains a minimal skeleton for the PRD: a FastAPI service, PDF ingestion pipeline (chunking + local Chroma storage), and embeddings fallback using `sentence-transformers` for local development.

Quickstart

1. Create a Python virtual environment and install deps:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

2. Run the FastAPI app:

```bash
uvicorn app.main:app --reload
```

3. Upload PDFs to `/ingest` and call `/query` to test retrieval (local dev uses sentence-transformers embeddings).

Notes
- Add real Vertex AI embeddings and Gemini integration in Phase 2.
- Chroma persistence directory: `./chroma_db`.

Vertex embeddings (optional production setup) 🔧
- To use Vertex/GenAI embeddings, set:
  - `USE_VERTEX_EMBEDDINGS=1`
  - Either `GOOGLE_API_KEY` (for `google.generativeai`) OR set up `GOOGLE_APPLICATION_CREDENTIALS`, `GOOGLE_CLOUD_PROJECT`, and `VERTEX_EMBEDDING_MODEL_RESOURCE` for `google-cloud-aiplatform`.
- The code will fall back to a local `sentence-transformers` model when `USE_VERTEX_EMBEDDINGS` is not enabled.

Gemini (LLM) integration notes
- Gemini 1.5 Flash integration is implemented behind a flag (`USE_GEMINI`). There are two supported ways to call Gemini:
  1) `google-generative-ai` (simpler key-based API). Set `USE_GEMINI=1` and `GOOGLE_API_KEY`.
  2) Vertex AI (`google-cloud-aiplatform`) — recommended for production. Set `USE_GEMINI=1`, `GOOGLE_CLOUD_PROJECT`, and `GEMINI_MODEL_RESOURCE` to the full model resource name (e.g. `projects/<proj>/locations/<loc>/models/<model>`). Ensure `GOOGLE_APPLICATION_CREDENTIALS` is set to a service account JSON.
- The generator uses a strict system prompt and will reply `I need a human expert to help.` when it cannot confidently answer from the provided context.
- For testing, both Gemini clients are mocked so you can validate pipeline logic without real credentials.
