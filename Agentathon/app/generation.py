"""Pluggable generation layer.

- If USE_GEMINI env var is truthy, attempt to call Gemini via `google.generativeai`.
- Otherwise, use a simple local generator that composes an answer from provided docs.

The public function is `generate_answer(question, docs, msme_name, language_hint)` which
returns a dict: {"text": str, "confidence": float, "should_escalate": bool}
"""
import os
import logging
from typing import List, Dict

logger = logging.getLogger(__name__)

try:
    import google.generativeai as genai  # optional
    _HAS_GENAI = True
except Exception:
    _HAS_GENAI = False

try:
    from google.cloud import aiplatform  # type: ignore
    _HAS_AIPLATFORM = True
except Exception:
    _HAS_AIPLATFORM = False


SYSTEM_PROMPT_TEMPLATE = (
    "You are the customer support assistant for {msme_name}. "
    "Use ONLY the provided context snippets to answer the user's question. "
    "If you cannot answer from the context or confidence < 0.6, reply exactly: 'I need a human expert to help.' "
    "Use English or Hinglish according to the user's language. Keep responses concise (<=150 words).\n\n"
)


def _local_generate(question: str, docs: List[Dict], msme_name: str) -> Dict:
    # Simple deterministic generator for local development: include first 1-2 docs and a short header
    if not docs:
        return {"text": "I need a human expert to help.", "confidence": 0.0, "should_escalate": True}

    top = docs[:2]
    sources = [d.get("metadata", {}).get("source") for d in top]
    texts = [d.get("text", "") for d in top]

    text = f"According to {sources[0] or msme_name}: {texts[0][:300]}"
    if len(texts) > 1:
        text += f"\n\nAlso: {texts[1][:300]}"

    return {"text": text, "confidence": 0.9, "should_escalate": False}


def _call_gemini_via_genai(system_prompt: str, user_prompt: str) -> str:
    # Thin wrapper for google.generativeai; raises if genai not available or misconfigured
    if not _HAS_GENAI:
        raise RuntimeError("google.generativeai is not installed; cannot call Gemini via genai")

    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise RuntimeError("GOOGLE_API_KEY not set; cannot call Gemini via genai")

    genai.configure(api_key=api_key)
    model = os.getenv("GEMINI_MODEL", "gemini-1.5-flash")
    resp = genai.chat.create(model=model, messages=[{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}], temperature=0.0)
    return resp.last


def _call_gemini_via_aiplatform(system_prompt: str, user_prompt: str) -> str:
    # Best-effort Vertex AI (aiplatform) call. Requires service account creds and model resource name.
    if not _HAS_AIPLATFORM:
        raise RuntimeError("google.cloud.aiplatform is not installed; cannot call Gemini via Vertex AI")

    project = os.getenv("GOOGLE_CLOUD_PROJECT")
    location = os.getenv("VERTEX_LOCATION", "us-central1")
    model_resource = os.getenv("GEMINI_MODEL_RESOURCE")

    if not (project and model_resource):
        raise RuntimeError("GEMINI_MODEL_RESOURCE and GOOGLE_CLOUD_PROJECT must be set to call Vertex AI")

    # model_resource should be the full resource name `projects/<proj>/locations/<loc>/models/<model>` or model id
    # Use the PredictionServiceClient for a predict call
    client = aiplatform.gapic.PredictionServiceClient()
    predictions = client.predict(
        endpoint=model_resource if model_resource.startswith("projects/") else f"projects/{project}/locations/{location}/models/{model_resource}",
        instances=[{"content": system_prompt + "\n\n" + user_prompt}],
        parameters={},
    )

    # Try to extract text from the response in a few common fields
    # The exact shape may vary; handle best-effort
    if hasattr(predictions, "predictions") and len(predictions.predictions) > 0:
        p = predictions.predictions[0]
        # If p is dict-like and has 'content' or 'text'
        if isinstance(p, dict):
            return p.get("content") or p.get("text") or str(p)
        return str(p)

    raise RuntimeError("Empty response from Vertex AI predict")


def generate_answer(question: str, docs: List[Dict], msme_name: str = "Your Company", language_hint: str = "auto") -> Dict:
    """Return a dict: {text, confidence, should_escalate}.

    Behavior:
    - If USE_GEMINI truthy, attempt to call Gemini and return its answer.
    - On any Gemini error, raise RuntimeError so caller can decide fallback or escalation.
    - Otherwise use the local generator.
    """
    use_gemini = os.getenv("USE_GEMINI", "0").lower() in ("1", "true", "yes")
    use_vertex = os.getenv("USE_VERTEX", "0").lower() in ("1", "true", "yes")

    system_prompt = SYSTEM_PROMPT_TEMPLATE.format(msme_name=msme_name)
    context = "\n\n".join([f"Source: {d.get('metadata', {}).get('source')}\n{d.get('text', '')[:1000]}" for d in docs[:5]])
    user_prompt = f"Context:\n{context}\n\nQuestion: {question}\n"

    # If the operator explicitly requested Vertex, prefer it
    if use_vertex:
        logger.info("Using Vertex AI for generation (explicit)")
        try:
            text = _call_gemini_via_aiplatform(system_prompt, user_prompt)
            if "I need a human expert to help" in text:
                return {"text": text, "confidence": 0.0, "should_escalate": True}
            return {"text": text, "confidence": 0.9, "should_escalate": False}
        except Exception:
            logger.exception("Vertex call failed")
            raise

    if use_gemini:
        logger.info("Using Gemini for generation")
        # Prefer google.generativeai if available, otherwise attempt Vertex AI
        try:
            if _HAS_GENAI:
                text = _call_gemini_via_genai(system_prompt + "\n\n" + user_prompt, user_prompt)
            elif _HAS_AIPLATFORM:
                text = _call_gemini_via_aiplatform(system_prompt, user_prompt)
            else:
                raise RuntimeError("No supported Gemini client available (install google-generative-ai or google-cloud-aiplatform)")

            if "I need a human expert to help" in text:
                return {"text": text, "confidence": 0.0, "should_escalate": True}
            return {"text": text, "confidence": 0.9, "should_escalate": False}
        except Exception as e:
            logger.exception("Gemini call failed")
            raise

    # Local fallback
    return _local_generate(question, docs, msme_name)
