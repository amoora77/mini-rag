import pytest
import numpy as np
from rag.retrieve import cosine_similarity, cosine_similarity_batch, top_k_indices


def test_cosine_similarity_identical():
    vec1 = np.array([1.0, 0.0, 0.0])
    vec2 = np.array([1.0, 0.0, 0.0])
    sim = cosine_similarity(vec1, vec2)
    assert np.isclose(sim, 1.0)


def test_cosine_similarity_orthogonal():
    vec1 = np.array([1.0, 0.0, 0.0])
    vec2 = np.array([0.0, 1.0, 0.0])
    sim = cosine_similarity(vec1, vec2)
    assert np.isclose(sim, 0.0)


def test_cosine_similarity_opposite():
    vec1 = np.array([1.0, 0.0, 0.0])
    vec2 = np.array([-1.0, 0.0, 0.0])
    sim = cosine_similarity(vec1, vec2)
    assert np.isclose(sim, -1.0)


def test_cosine_similarity_batch():
    query_vec = np.array([1.0, 0.0, 0.0])
    vectors = np.array([
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [-1.0, 0.0, 0.0],
        [0.5, 0.5, 0.0],
    ])

    similarities = cosine_similarity_batch(query_vec, vectors)

    assert len(similarities) == 4
    assert np.isclose(similarities[0], 1.0)
    assert np.isclose(similarities[1], 0.0)
    assert np.isclose(similarities[2], -1.0)
    assert similarities[3] > 0.0


def test_top_k_indices_simple():
    scores = np.array([0.1, 0.5, 0.3, 0.9, 0.2])
    k = 3

    indices = top_k_indices(scores, k)

    assert len(indices) == 3
    assert indices[0] == 3
    assert indices[1] == 1
    assert indices[2] == 2


def test_top_k_indices_all():
    scores = np.array([0.1, 0.5, 0.3])
    k = 5

    indices = top_k_indices(scores, k)

    assert len(indices) == 3


def test_top_k_indices_single():
    scores = np.array([0.1, 0.5, 0.3, 0.9, 0.2])
    k = 1

    indices = top_k_indices(scores, k)

    assert len(indices) == 1
    assert indices[0] == 3


def test_cosine_similarity_zero_vector():
    vec1 = np.array([1.0, 2.0, 3.0])
    vec2 = np.array([0.0, 0.0, 0.0])

    sim = cosine_similarity(vec1, vec2)

    assert sim == 0.0


def test_cosine_similarity_batch_normalization():
    query_vec = np.array([2.0, 0.0, 0.0])
    vectors = np.array([
        [4.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
    ])

    similarities = cosine_similarity_batch(query_vec, vectors)

    assert np.isclose(similarities[0], 1.0)
    assert np.isclose(similarities[1], 1.0)
