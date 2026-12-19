from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any

from services.session_store import DocumentRecord

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has",
    "he", "in", "is", "it", "its", "of", "on", "that", "the", "to", "was",
    "were", "will", "with", "this", "these", "those", "or", "not", "can",
    "if", "into", "their", "they", "you", "your", "we", "our", "which",
    "what", "when", "where", "who", "why", "how", "about", "explain", "tell",
}


def tokenize(text: str) -> list[str]:
    """Tokenize English and Unicode/Bangla words cleanly."""
    tokens = re.findall(r"[\w\u0980-\u09FF]+", text.lower())
    return [t for t in tokens if len(t) > 1 and t not in STOPWORDS]


def cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def sparse_cosine(vec_a: dict[str, float], vec_b: dict[str, float]) -> float:
    if not vec_a or not vec_b:
        return 0.0
    if len(vec_a) > len(vec_b):
        vec_a, vec_b = vec_b, vec_a
    dot = sum(w * vec_b.get(tok, 0.0) for tok, w in vec_a.items())
    norm_a = math.sqrt(sum(w * w for w in vec_a.values()))
    norm_b = math.sqrt(sum(w * w for w in vec_b.values()))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


class RAGRetriever:
    """
    Hybrid document retriever supporting OpenAI vector embeddings when configured
    and zero-dependency TF-IDF semantic ranking as built-in fallback.
    """

    def __init__(self, ai_service: Any | None = None) -> None:
        self.ai_service = ai_service

    def index_document(self, doc: DocumentRecord) -> None:
        """Compute dense embeddings if AI API is available; TF-IDF is always ready."""
        if not self.ai_service or not self.ai_service.has_api_key:
            return
        texts = [c["text"] for c in doc.chunks]
        if not texts:
            return
        embeddings = self.ai_service.embed_texts(texts)
        if embeddings and len(embeddings) == len(doc.chunks):
            for chunk, emb in zip(doc.chunks, embeddings):
                chunk["embedding"] = emb

    def retrieve(
        self,
        query: str,
        documents: list[DocumentRecord],
        top_k: int = 5,
    ) -> list[dict[str, Any]]:
        """Retrieve top-k chunks across selected documents with source and page metadata."""
        all_chunks = [chunk for doc in documents for chunk in doc.chunks]
        if not all_chunks:
            return []

        # Attempt dense vector retrieval if chunks have embeddings and API key is available
        if (
            self.ai_service
            and self.ai_service.has_api_key
            and all(c.get("embedding") is not None for c in all_chunks)
        ):
            q_embs = self.ai_service.embed_texts([query])
            if q_embs:
                q_vec = q_embs[0]
                scored = []
                for c in all_chunks:
                    score = cosine_similarity(q_vec, c["embedding"])
                    scored.append((score, c))
                scored.sort(key=lambda item: item[0], reverse=True)
                return [
                    self._format_result(c, score)
                    for score, c in scored[:top_k]
                ]

        # Built-in TF-IDF + phrase boost retrieval
        return self._tfidf_retrieve(query, all_chunks, top_k=top_k)

    def _tfidf_retrieve(
        self,
        query: str,
        chunks: list[dict[str, Any]],
        top_k: int = 5,
    ) -> list[dict[str, Any]]:
        chunk_tokens = [tokenize(c["text"]) for c in chunks]
        total_docs = len(chunks)

        df: Counter[str] = Counter()
        for tokens in chunk_tokens:
            df.update(set(tokens))

        idf: dict[str, float] = {
            tok: math.log((1 + total_docs) / (1 + freq)) + 1.0
            for tok, freq in df.items()
        }

        q_tokens = tokenize(query)
        q_tf = Counter(q_tokens)
        q_vec = {
            tok: (1 + math.log(cnt)) * idf.get(tok, 1.0)
            for tok, cnt in q_tf.items()
        }

        query_lower = query.lower().strip()
        scored: list[tuple[float, dict[str, Any]]] = []
        for chunk, tokens in zip(chunks, chunk_tokens):
            tf = Counter(tokens)
            c_vec = {
                tok: (1 + math.log(cnt)) * idf.get(tok, 1.0)
                for tok, cnt in tf.items()
            }
            score = sparse_cosine(q_vec, c_vec)
            # Boost exact substring match
            if query_lower and len(query_lower) > 3 and query_lower in chunk["text"].lower():
                score += 0.25
            scored.append((score, chunk))

        scored.sort(key=lambda item: item[0], reverse=True)
        results = [
            self._format_result(c, s)
            for s, c in scored[:top_k]
            if s > 0
        ]
        # If query had zero keyword overlap, return opening chunks so user still gets context
        if not results:
            results = [self._format_result(c, 0.01) for c in chunks[:min(top_k, len(chunks))]]
        return results

    @staticmethod
    def _format_result(chunk: dict[str, Any], score: float) -> dict[str, Any]:
        return {
            "chunk_id": chunk["chunk_id"],
            "doc_id": chunk["doc_id"],
            "filename": chunk["filename"],
            "page_num": chunk["page_num"],
            "text": chunk["text"],
            "score": round(float(score), 4),
        }
