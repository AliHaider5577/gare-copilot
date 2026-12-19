"""Multilingual sentence embeddings, run locally (free, no rate limits, data stays on the laptop).

Default model: intfloat/multilingual-e5-small (~118M parameters, ~470 MB download once, 384-dim vectors).
It was trained on ~100 languages, so an English query and an Italian title about the same thing land close
together. That's what makes "We clean hospitals" find "SERVIZIO DI PULIZIA PRESSO PRESIDI OSPEDALIERI".

e5 models expect a prefix: "query: " for what the user types, "passage: " for the documents.
Vectors are normalised, so cosine similarity = dot product.

ANAC titles are ALL CAPS. Models are trained mostly on normal text, and capitals split into rare, unusual
sub-word pieces, so we lowercase every text before embedding (measured in notebook 02).
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

DEFAULT_MODEL = "intfloat/multilingual-e5-small"


def pick_device() -> str:
    try:
        import torch
        if torch.backends.mps.is_available():
            return "mps"
        if torch.cuda.is_available():
            return "cuda"
    except ImportError:
        pass
    return "cpu"


class Embedder:
    def __init__(self, model_name: str = DEFAULT_MODEL, device: str | None = None, batch_size: int = 64):
        from sentence_transformers import SentenceTransformer  # imported here so tests don't need it
        self.name = model_name
        self.device = device or pick_device()
        self.model = SentenceTransformer(model_name, device=self.device)
        self.batch_size = batch_size
        self.e5 = "e5" in model_name.lower()
        self.lowercase = True

    def encode(self, texts: list[str], kind: str = "passage", show_progress: bool = False) -> np.ndarray:
        if self.lowercase:
            texts = [t.lower() for t in texts]
        if self.e5:
            texts = [f"{'query' if kind == 'query' else 'passage'}: {t}" for t in texts]
        v = self.model.encode(texts, batch_size=self.batch_size, normalize_embeddings=True,
                              show_progress_bar=show_progress, convert_to_numpy=True)
        return v.astype(np.float32)


def cached_encode(embedder, texts: list[str], cache_dir: Path, tag: str, kind: str = "passage") -> np.ndarray:
    """Embed a fixed list of texts once and keep the result on disk (float16 halves the size).
    The file name contains a hash of the texts and the model, so a changed corpus is never mixed up."""
    variant = f"{embedder.name}|{kind}|lower={getattr(embedder, 'lowercase', False)}"
    h = hashlib.sha1(("\n".join(texts) + variant).encode()).hexdigest()[:12]
    path = Path(cache_dir) / f"emb_{tag}_{h}.npy"
    if path.exists():
        return np.load(path).astype(np.float32)
    v = embedder.encode(texts, kind=kind, show_progress=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, v.astype(np.float16))
    return v
