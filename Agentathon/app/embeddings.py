"""Embeddings provider with optional Vertex/Generative API support and a local fallback.

Behavior:
- If environment variable USE_VERTEX_EMBEDDINGS is set to "1" or "true", attempt to use
a cloud provider (prefer google.generativeai, then google.cloud.aiplatform).
- Otherwise, use SentenceTransformer locally (model from config.EMBEDDING_MODEL_NAME).

The implementation is careful to fail fast with clear messaging if cloud provider is requested
but not configured.
"""
import os
import logging
from typing import List

logger = logging.getLogger(__name__)

try:
    # optional deps
    import google.generativeai as genai  # type: ignore
    _HAS_GENAI = True
except Exception:
    _HAS_GENAI = False

try:
    from google.cloud import aiplatform  # type: ignore
    _HAS_AIPLATFORM = True
except Exception:
    _HAS_AIPLATFORM = False

from sentence_transformers import SentenceTransformer
from .config import EMBEDDING_MODEL_NAME


_local_model = None


def get_local_model():
    global _local_model
    if _local_model is None:
        _local_model = SentenceTransformer(EMBEDDING_MODEL_NAME)
    return _local_model


def _vertex_embeddings(texts: List[str]) -> List[List[float]]:
    """Attempt to call a Vertex-style embeddings API.

    Preference order:
    1) google.generativeai (if installed and configured)
    2) google.cloud.aiplatform (if installed and configured)
    """
    if _HAS_GENAI:
        api_key = os.getenv("GOOGLE_API_KEY")
        if not api_key:
            raise RuntimeError("GOOGLE_API_KEY not set for google.generativeai usage")
        genai.configure(api_key=api_key)
        model = os.getenv("VERTEX_EMBEDDING_MODEL", "textembedding-gecko")
        resp = genai.embeddings.create(model=model, input=texts)
        return [d.embedding for d in resp.data]

    if _HAS_AIPLATFORM:
        # Simple wrapper that uses the aiplatform client via gapic if available.
        # This code path requires that the environment has GOOGLE_APPLICATION_CREDENTIALS set
        # and that the correct project/location/model resource is available.
        # We choose not to fully implement all edge cases here; this is a best-effort call.
        client = aiplatform.gapic.EmbeddingServiceClient()
        project = os.getenv("GOOGLE_CLOUD_PROJECT")
        location = os.getenv("VERTEX_LOCATION", "us-central1")
        model = os.getenv("VERTEX_EMBEDDING_MODEL_RESOURCE")
        if not (project and model):
            raise RuntimeError("GOOGLE_CLOUD_PROJECT and VERTEX_EMBEDDING_MODEL_RESOURCE must be set to use Vertex embeddings")
        parent = f"projects/{project}/locations/{location}"
        # The gapic EmbeddingServiceClient API expects a call similar to 'create_embeddings'.
        # Keep a thin wrapper - actual proto usage may differ depending on client library version.
        response = client.create_embeddings(model=model, parent=parent, input=texts)
        return [e.embedding for e in response.embeddings]

    raise RuntimeError("No supported Vertex embeddings client available. Install 'google-generative-ai' or 'google-cloud-aiplatform'.")


def get_embeddings(texts: List[str]) -> List[List[float]]:
    """Return embeddings for a list of texts.

    If USE_VERTEX_EMBEDDINGS is truthy, attempt a cloud call; otherwise use local model.
    """
    use_vertex = os.getenv("USE_VERTEX_EMBEDDINGS", "0").lower() in ("1", "true", "yes")
    if use_vertex:
        logger.info("Using Vertex/GenAI embeddings provider")
        return _vertex_embeddings(texts)

    # Local fallback
    model = get_local_model()
    embeddings = model.encode(texts, show_progress_bar=False)
    return embeddings.tolist() if hasattr(embeddings, "tolist") else embeddings
