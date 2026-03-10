"""
similarity.py

AI/NLP logic:
- Convert texts into dense vector embeddings using a Sentence Transformer model.
- Use cosine similarity between each resume embedding and the job description embedding.
- Higher cosine similarity => more semantically aligned content.

Model:
- all-MiniLM-L6-v2 (fast, strong baseline for semantic similarity).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List, Sequence

import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity


@dataclass(frozen=True)
class RankedResult:
    filename: str
    score: float
    resume_text_preview: str


_MODEL_NAME = "all-MiniLM-L6-v2"
_model_singleton: SentenceTransformer | None = None


_NON_ALNUM_RE = re.compile(r"[^a-z0-9\s]+")
_MULTISPACE_RE = re.compile(r"\s+")


def preprocess_text(text: str) -> str:
    """
    Basic preprocessing required by spec:
    - lowercase
    - remove special characters (keep letters/numbers/whitespace)
    - collapse repeated whitespace
    """
    t = (text or "").lower()
    t = _NON_ALNUM_RE.sub(" ", t)
    t = _MULTISPACE_RE.sub(" ", t).strip()
    return t


def get_model() -> SentenceTransformer:
    """
    Lazy-load the embedding model once per process.
    This avoids re-downloading/re-initializing on every request.
    """
    global _model_singleton
    if _model_singleton is None:
        _model_singleton = SentenceTransformer(_MODEL_NAME)
    return _model_singleton


def embed_texts(texts: Sequence[str]) -> np.ndarray:
    """
    Create embeddings for a list of texts.

    Returns:
        numpy array of shape (len(texts), embedding_dim)
    """
    model = get_model()
    # normalize_embeddings=True makes cosine similarity equivalent to dot-product,
    # and improves numerical stability.
    cleaned = [preprocess_text(t) for t in texts]
    emb = model.encode(cleaned, normalize_embeddings=True)
    return np.asarray(emb, dtype=np.float32)


def rank_resumes(
    resumes: List[tuple[str, str]],
    job_description: str,
    preview_chars: int = 240,
) -> List[RankedResult]:
    """
    Rank resumes by semantic similarity to the job description.

    Args:
        resumes: list of (filename, resume_text)
        job_description: job description string
        preview_chars: number of chars shown in UI
    """
    jd = (job_description or "").strip()
    if not jd:
        raise ValueError("Job description cannot be empty.")

    # Build embeddings: one for JD, N for resumes.
    resume_texts = [t for _, t in resumes]
    all_embeddings = embed_texts([jd] + resume_texts)
    jd_emb = all_embeddings[0:1]  # shape (1, d)
    resume_embs = all_embeddings[1:]  # shape (n, d)

    # Cosine similarity between each resume and JD.
    # Output shape: (n, 1) -> flatten to (n,)
    scores = cosine_similarity(resume_embs, jd_emb).reshape(-1)

    results: List[RankedResult] = []
    for (filename, text), score in zip(resumes, scores, strict=False):
        preview = (text or "").replace("\n", " ").strip()
        if len(preview) > preview_chars:
            preview = preview[: preview_chars - 1] + "…"
        results.append(RankedResult(filename=filename, score=float(score), resume_text_preview=preview))

    # Highest score first
    results.sort(key=lambda r: r.score, reverse=True)
    return results

