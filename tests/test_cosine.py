"""
Milestone 4: Cosine similarity correctness and L2 normalization checks.
"""
import pytest
import numpy as np

from lib.embeddings import (
    TfidfSvdProvider,
    _l2_normalize,
    cosine_similarity,
)


def test_l2_normalize_unit_norm():
    X = np.array([[3.0, 4.0], [1.0, 0.0]], dtype=np.float32)
    Y = _l2_normalize(X)
    norms = np.linalg.norm(Y, axis=1)
    np.testing.assert_allclose(norms, np.ones(2), rtol=1e-5)
    np.testing.assert_allclose(Y[0], [0.6, 0.8], rtol=1e-5)
    np.testing.assert_allclose(Y[1], [1.0, 0.0], rtol=1e-5)


def test_l2_normalize_zero_vector():
    X = np.array([[0.0, 0.0]], dtype=np.float32)
    Y = _l2_normalize(X)
    np.testing.assert_allclose(Y, [[0.0, 0.0]], rtol=1e-5)


def test_cosine_similarity_normalized_is_dot_product():
    a = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
    b = np.array([[1.0, 0.0, 0.0], [0.5, 0.5, 0.5]], dtype=np.float32)
    a = _l2_normalize(a)
    b = _l2_normalize(b)
    sim = cosine_similarity(a, b)
    # (1,0,0) . (1,0,0) = 1; (1,0,0) . (0.5,0.5,0.5) normalized = 1/sqrt(3)
    expected_01 = 1.0 / np.sqrt(3)
    assert sim.shape == (2, 2)
    np.testing.assert_allclose(sim[0, 0], 1.0, rtol=1e-5)
    np.testing.assert_allclose(sim[0, 1], expected_01, rtol=1e-5)


def test_cosine_similarity_identical_vectors():
    a = _l2_normalize(np.array([[1.0, 2.0, 3.0]], dtype=np.float32))
    sim = cosine_similarity(a, a)
    np.testing.assert_allclose(sim[0, 0], 1.0, rtol=1e-5)


def test_tfidf_svd_provider_embed_shape():
    provider = TfidfSvdProvider(n_components=32)
    texts = ["first document", "second document", "third one"]
    emb = provider.embed(texts)
    assert emb.shape == (3, 32)
    assert emb.dtype == np.float32


def test_tfidf_svd_provider_l2_normalized():
    provider = TfidfSvdProvider(n_components=32)
    texts = ["hello world", "world of python", "python programming"]
    emb = provider.embed(texts)
    norms = np.linalg.norm(emb, axis=1)
    np.testing.assert_allclose(norms, np.ones(3), rtol=1e-4)


def test_tfidf_svd_provider_similar_texts_higher_similarity():
    provider = TfidfSvdProvider(n_components=64)
    texts = [
        "machine learning tutorial",
        "machine learning guide",
        "cooking pasta recipe",
    ]
    emb = provider.embed(texts)
    sim_01 = np.dot(emb[0], emb[1])
    sim_02 = np.dot(emb[0], emb[2])
    assert sim_01 > sim_02


def test_tfidf_svd_provider_empty_list():
    provider = TfidfSvdProvider(n_components=32)
    emb = provider.embed([])
    assert emb.shape == (0, 32)
