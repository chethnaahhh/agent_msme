from typing import List, Dict, Tuple
from .chroma_client import get_or_create_collection
from . import embeddings
from .config import CHUNK_SIZE
from chromadb.errors import InvalidArgumentError
from .errors import EmbeddingDimensionMismatch


NEGATIVE_KEYWORDS = ["not happy", "angry", "disappointed", "bad", "frustrat", "cancel", "refund", "do not", "don't", "cannot", "can't"]


def retrieve_top_k(collection_name: str, query: str, top_k: int = 3) -> List[Dict]:
    collection = get_or_create_collection(collection_name)
    q_emb = embeddings.get_embeddings([query])[0]

    # Proactive check: compare stored embedding dimension (if any) with the query embedding
    try:
        # Try to read one stored embedding to infer collection dimension
        info = collection.get(include=["embeddings", "metadatas"])
        emb_list = info.get("embeddings")
        if emb_list is not None and len(emb_list) > 0:
            stored_dim = len(emb_list[0])
            query_dim = len(q_emb)
            if stored_dim != query_dim:
                raise EmbeddingDimensionMismatch(f"Collection expecting embedding with dimension of {stored_dim}, got {query_dim}")
    except EmbeddingDimensionMismatch:
        raise
    except Exception:
        # If collection.get fails for any reason, continue and let query raise if it does
        pass

    try:
        results = collection.query(query_embeddings=[q_emb], n_results=top_k, include=["documents", "metadatas", "distances"]) or {}
    except InvalidArgumentError as e:
        # Chroma raises an InvalidArgumentError when embedding dimension doesn't match
        # Rewrap with a clearer domain-specific exception for higher layers to handle.
        raise EmbeddingDimensionMismatch(str(e))

    out = []
    if results and len(results.get("documents", []))>0:
        for doc_list, meta_list, dist_list in zip(results['documents'], results['metadatas'], results['distances']):
            for d, m, dist in zip(doc_list, meta_list, dist_list):
                out.append({"text": d, "metadata": m, "distance": dist})
    return out


def score_confidence(distances: List[float]) -> float:
    if not distances:
        return 0.0
    # Simple heuristic: smaller distance -> higher confidence; distances may be 0..inf
    avg = sum(distances) / len(distances)
    # If any distance is essentially zero, it's a perfect match
    if any(d <= 1e-9 for d in distances):
        return 1.0
    # Transform to a 0..1 scale with diminishing returns
    conf = max(0.0, 1.0 - (avg))
    return min(1.0, conf)


def detect_negative_sentiment(text: str) -> bool:
    t = text.lower()
    return any(k in t for k in NEGATIVE_KEYWORDS)


from .generation import generate_answer


def generate_answer_from_docs(question: str, docs: List[Dict], msme_name: str = "Your Company") -> Tuple[str, float, bool, str]:
    # If no docs, escalate
    if not docs:
        return ("I need a human expert to help.", 0.0, True, "no_retrieval")

    distances = [d['distance'] for d in docs]
    retrieval_confidence = score_confidence(distances)

    # If retrieval confidence is very low, escalate without calling the LLM
    if retrieval_confidence < 0.6:
        return ("I need a human expert to help.", retrieval_confidence, True, "low_confidence")

    # Call the generation layer (Gemini when configured) to produce a final answer
    try:
        gen = generate_answer(question, docs, msme_name=msme_name)
    except Exception:
        # If Gemini is configured but fails, escalate
        return ("I need a human expert to help.", retrieval_confidence, True, "generation_failed")

    # If the model asked for a human, escalate
    if gen.get("should_escalate"):
        return (gen.get("text"), gen.get("confidence", 0.0), True, "model_escalation")

    # Prefer combining retrieval_confidence and model confidence in a simple way
    model_conf = gen.get("confidence", 0.0)
    combined_conf = min(1.0, (retrieval_confidence + model_conf) / 2)

    return (gen.get("text"), combined_conf, False, None)


def answer_query(session_id: str, user_id: str, message: str, collection_name: str = "default", msme_name: str = "Your Company") -> Dict:
    docs = retrieve_top_k(collection_name, message, top_k=3)
    answer, confidence, handoff, handoff_reason = generate_answer_from_docs(message, docs, msme_name=msme_name)

    # Negative sentiment forces handoff
    if detect_negative_sentiment(message):
        handoff = True
        handoff_reason = handoff_reason or "negative_sentiment"

    sources = list(dict.fromkeys([d['metadata'].get('source') for d in docs if d.get('metadata') and d['metadata'].get('source')]))

    return {
        "answer": answer,
        "sources": sources,
        "confidence": confidence,
        "handoff": handoff,
        "handoff_reason": handoff_reason,
        "retrieved_count": len(docs)
    }
