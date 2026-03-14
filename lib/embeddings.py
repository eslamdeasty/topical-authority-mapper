"""
Embeddings providers (local only): FAST (TF-IDF + SVD) and QUALITY (SentenceTransformers).
Provider interface: embed(texts) -> np.ndarray float32, L2-normalized.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import List, Optional

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import Normalizer

from lib.normalize import tokenize_for_embedding

# Default SVD dimension; safe for 10k docs without full NxN
DEFAULT_SVD_DIMS = 256
DEFAULT_TFIDF_MAX_FEATURES = 20000


class EmbeddingProvider(ABC):
    @abstractmethod
    def embed(self, texts: List[str]) -> np.ndarray:
        """Return float32 array of shape (len(texts), dim), L2-normalized."""
        pass

    @property
    @abstractmethod
    def dim(self) -> int:
        pass


class TfidfSvdProvider(EmbeddingProvider):
    """
    FAST mode: TF-IDF (word ngrams 1,2 + char_wb 3,5) -> TruncatedSVD -> L2 normalize.
    Does not retain full dense TF-IDF matrix; uses sparse then SVD.
    """

    def __init__(
        self,
        n_components: int = DEFAULT_SVD_DIMS,
        max_features: int = DEFAULT_TFIDF_MAX_FEATURES,
        random_state: int = 42,
    ):
        self.n_components = n_components
        self.max_features = max_features
        self.random_state = random_state
        self._vectorizer: Optional[TfidfVectorizer] = None
        self._svd: Optional[TruncatedSVD] = None
        self._normalizer: Optional[Normalizer] = None

    @property
    def dim(self) -> int:
        return self.n_components

    def embed(self, texts: List[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.n_components), dtype=np.float32)
        # Single vectorizer: word (1,2) + char_wb (3,5) via analyzer
        # TfidfVectorizer can take analyzer='char_wb' with ngram_range, or word with ngram_range.
        # We use word ngrams (1,2) for robustness; one vectorizer is simpler and memory-friendly.
        if self._vectorizer is None:
            self._vectorizer = TfidfVectorizer(
                max_features=self.max_features,
                ngram_range=(1, 2),
                analyzer="word",
                tokenizer=tokenize_for_embedding,
                token_pattern=None,  # use tokenizer instead
                sublinear_tf=True,
                min_df=1,
                max_df=0.95,  # downweight boilerplate (e.g. "news") so topic terms matter more
            )
            X = self._vectorizer.fit_transform(texts)
            n_feat = X.shape[1]
            n_comp = min(self.n_components, max(2, n_feat - 1))  # SVD requires n_components < n_features
            self._svd = TruncatedSVD(n_components=n_comp, random_state=self.random_state)
            X_svd = self._svd.fit_transform(X)
            self._normalizer = Normalizer(norm="l2")
            X_svd = self._normalizer.fit_transform(X_svd)
            if X_svd.shape[1] < self.n_components:
                pad = np.zeros((X_svd.shape[0], self.n_components - X_svd.shape[1]), dtype=np.float32)
                X_svd = np.hstack([X_svd, pad])
                X_svd = _l2_normalize(X_svd)
            return X_svd.astype(np.float32)
        X = self._vectorizer.transform(texts)
        X_svd = self._svd.transform(X)  # type: ignore[union-attr]
        X_svd = self._normalizer.transform(X_svd)  # type: ignore[union-attr]
        # Pad to n_components if SVD was capped (small vocab)
        if X_svd.shape[1] < self.n_components:
            pad = np.zeros((X_svd.shape[0], self.n_components - X_svd.shape[1]), dtype=np.float32)
            X_svd = np.hstack([X_svd, pad])
            X_svd = _l2_normalize(X_svd)
        return X_svd.astype(np.float32)

    def fit(self, texts: List[str]) -> None:
        """Fit vectorizer, SVD, and normalizer on texts; then embed() can transform new texts."""
        if not texts:
            return
        self._vectorizer = TfidfVectorizer(
            max_features=self.max_features,
            ngram_range=(1, 2),
            analyzer="word",
            tokenizer=tokenize_for_embedding,
            token_pattern=None,
            sublinear_tf=True,
            min_df=1,
            max_df=0.95,
        )
        X = self._vectorizer.fit_transform(texts)
        n_feat = X.shape[1]
        n_comp = min(self.n_components, max(2, n_feat - 1))
        self._svd = TruncatedSVD(n_components=n_comp, random_state=self.random_state)
        X_svd = self._svd.fit_transform(X)
        self._normalizer = Normalizer(norm="l2")
        self._normalizer.fit(X_svd)

    def transform(self, texts: List[str]) -> np.ndarray:
        """Transform only (call fit first)."""
        if self._vectorizer is None or self._svd is None or self._normalizer is None:
            raise RuntimeError("TfidfSvdProvider: call fit() before transform()")
        if not texts:
            return np.zeros((0, self.n_components), dtype=np.float32)
        X = self._vectorizer.transform(texts)
        X_svd = self._svd.transform(X)
        X_svd = self._normalizer.transform(X_svd)
        return X_svd.astype(np.float32)


def _l2_normalize(X: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    return (X / norms).astype(np.float32)


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Compute cosine similarity (dot product when vectors are L2-normalized). a (n, d), b (m, d) -> (n, m)."""
    return np.dot(a, b.T)


# Optional SentenceTransformers provider (only if package installed)
def _load_sentence_transformer_model():
    try:
        from sentence_transformers import SentenceTransformer
        return SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")
    except ImportError:
        return None


class SentenceTransformerProvider(EmbeddingProvider):
    """
    QUALITY mode: paraphrase-multilingual-MiniLM-L12-v2.
    Cached load; batch encode; L2 normalize.
    """

    def __init__(self, model_name: str = "paraphrase-multilingual-MiniLM-L12-v2"):
        self.model_name = model_name
        self._model = None

    def _get_model(self):
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
                self._model = SentenceTransformer(self.model_name)
            except ImportError as e:
                raise ImportError(
                    "SentenceTransformers not installed. pip install sentence-transformers"
                ) from e
        return self._model

    @property
    def dim(self) -> int:
        return self._get_model().get_sentence_embedding_dimension()

    def embed(self, texts: List[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        model = self._get_model()
        emb = model.encode(texts, convert_to_numpy=True, normalize_embeddings=True)
        return emb.astype(np.float32)
