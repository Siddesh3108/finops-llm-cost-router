"""CPU text embedders. All return L2-normalised float32 vectors (cosine == dot product).

* ``tfidf_svd``  : default. Word + character TF-IDF projected with truncated SVD (LSA).
                   Fits in seconds, needs no download, ~0.7 ms per query on one CPU core.
* ``fastembed``  : optional. ONNX sentence-embedding model on CPU (``pip install fastembed``).
                   Downloads the model once; better paraphrase matching than LSA.
* ``hashing``    : stateless character n-gram hashing; a last-resort fallback.
"""
from __future__ import annotations

import hashlib
import logging
from typing import Optional, Sequence, Tuple

import numpy as np
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import HashingVectorizer, TfidfVectorizer

log = logging.getLogger("finops.embed")


def l2_normalize(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    if x.ndim == 1:
        x = x[None, :]
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return (x / np.maximum(norms, 1e-12)).astype(np.float32)


class Embedder:
    name = "base"
    dim = 0
    picklable = True

    def encode(self, texts: Sequence[str]) -> np.ndarray:  # pragma: no cover - interface
        raise NotImplementedError

    def encode_one(self, text: str) -> np.ndarray:
        return self.encode([text])[0]

    @property
    def fingerprint(self) -> str:
        """Identifies the embedding space; the cache is invalidated when it changes."""
        return f"{self.name}:{self.dim}"


class TfidfSvdEmbedder(Embedder):
    name = "tfidf_svd"

    def __init__(self, n_components: int = 256, seed: int = 42):
        self.n_components = n_components
        self.seed = seed
        self.word: Optional[TfidfVectorizer] = None
        self.char: Optional[TfidfVectorizer] = None
        self._pw: Optional[np.ndarray] = None
        self._pc: Optional[np.ndarray] = None
        self.dim = 0
        self._fp = ""

    def fit(self, texts: Sequence[str]) -> "TfidfSvdEmbedder":
        texts = [t for t in texts]
        if len(texts) < 3:
            raise ValueError("need at least 3 texts to fit the embedder")
        self.word = TfidfVectorizer(
            ngram_range=(1, 2), sublinear_tf=True, strip_accents="unicode", dtype=np.float32
        )
        xw = self.word.fit_transform(texts)
        self.char = TfidfVectorizer(
            analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, min_df=2, dtype=np.float32
        )
        try:
            xc = self.char.fit_transform(texts)
        except ValueError:  # empty vocabulary on a tiny corpus
            self.char = TfidfVectorizer(
                analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, min_df=1, dtype=np.float32
            )
            xc = self.char.fit_transform(texts)
        x = sparse.hstack([xw, xc]).tocsr()
        k = max(2, min(self.n_components, x.shape[1] - 1, x.shape[0] - 1))
        svd = TruncatedSVD(n_components=k, algorithm="randomized", n_iter=5, random_state=self.seed)
        svd.fit(x)
        # TruncatedSVD.transform is X @ components_.T; a contiguous copy makes single-query
        # encoding ~30x faster than calling svd.transform.
        proj = np.ascontiguousarray(svd.components_.T.astype(np.float32))
        n_word = xw.shape[1]
        self._pw = np.ascontiguousarray(proj[:n_word])
        self._pc = np.ascontiguousarray(proj[n_word:])
        self.dim = int(k)
        step = max(1, proj.shape[0] // 512)
        digest = hashlib.sha1(np.ascontiguousarray(proj[::step]).tobytes()).hexdigest()[:12]
        self._fp = f"tfidf_svd:{self.dim}:{digest}"
        return self

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        texts = list(texts)
        if self.word is None or self.char is None or self._pw is None or self._pc is None:
            raise RuntimeError("embedder is not fitted")
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        z = (self.word.transform(texts) @ self._pw) + (self.char.transform(texts) @ self._pc)
        return l2_normalize(np.asarray(z))

    @property
    def fingerprint(self) -> str:
        return self._fp or super().fingerprint


class HashingEmbedder(Embedder):
    name = "hashing"

    def __init__(self, dim: int = 512):
        self.dim = dim
        self._vec = HashingVectorizer(
            n_features=dim, analyzer="char_wb", ngram_range=(3, 5),
            alternate_sign=False, norm=None, dtype=np.float32,
        )

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        texts = list(texts)
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        x = self._vec.transform(texts)
        x.data = np.sqrt(x.data)
        return l2_normalize(x.toarray())


class FastEmbedEmbedder(Embedder):
    """ONNX sentence embeddings on CPU via the optional ``fastembed`` package."""

    name = "fastembed"
    picklable = False

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5", cache_dir: Optional[str] = None):
        from fastembed import TextEmbedding  # ImportError is handled by make_embedder

        self.model_name = model_name
        kwargs = {"model_name": model_name}
        if cache_dir:
            kwargs["cache_dir"] = cache_dir
        self._model = TextEmbedding(**kwargs)
        self.dim = 0
        self.dim = int(self.encode(["dimension probe"]).shape[1])

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        texts = list(texts)
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        vecs = np.asarray(list(self._model.embed(texts)), dtype=np.float32)
        return l2_normalize(vecs)

    @property
    def fingerprint(self) -> str:
        return f"fastembed:{self.model_name}:{self.dim}"


def make_embedder(
    kind: str,
    train_texts: Optional[Sequence[str]] = None,
    model_name: str = "BAAI/bge-small-en-v1.5",
    seed: int = 42,
    cache_dir: Optional[str] = None,
) -> Embedder:
    """Create an embedder, falling back gracefully (never raises for optional backends)."""
    if kind == "fastembed":
        try:
            return FastEmbedEmbedder(model_name, cache_dir=cache_dir)
        except Exception as exc:  # ImportError, download/network errors, ONNX runtime issues
            log.warning("fastembed unavailable (%s: %s); falling back to tfidf_svd", type(exc).__name__, exc)
            kind = "tfidf_svd"
    if kind == "hashing":
        return HashingEmbedder()
    if train_texts is None:
        raise ValueError("tfidf_svd needs training texts")
    return TfidfSvdEmbedder(seed=seed).fit(train_texts)


def resolve_embedder(kind: str, model_name: str, cache_dir: Optional[str] = None) -> Tuple[str, Optional[Embedder]]:
    """Decide which embedder will really be used (optional backends may be unavailable).

    Returns (effective_kind, preloaded_instance_or_None). A fastembed instance is returned
    so the ONNX model is not loaded twice.
    """
    if kind == "fastembed":
        try:
            emb = FastEmbedEmbedder(model_name, cache_dir=cache_dir)
            return "fastembed", emb
        except Exception as exc:  # ImportError, offline model download, ONNX runtime problems
            log.warning("fastembed unavailable (%s: %s); using tfidf_svd instead", type(exc).__name__, exc)
            return "tfidf_svd", None
    return kind, None
