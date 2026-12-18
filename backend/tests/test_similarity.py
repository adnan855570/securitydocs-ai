"""Tests for app.embeddings.similarity.cosine_similarity.

Small hand-made vectors make the expected answers obvious.
"""

import pytest

from app.embeddings.similarity import cosine_similarity


def test_vector_with_itself_is_1() -> None:
    vector = [0.3, -1.2, 4.5, 0.01]

    # pytest.approx allows tiny floating-point rounding (e.g. 0.9999999999).
    assert cosine_similarity(vector, vector) == pytest.approx(1.0)


def test_orthogonal_vectors_are_0() -> None:
    # [1, 0] points along x, [0, 1] along y: a 90-degree angle.
    assert cosine_similarity([1.0, 0.0], [0.0, 1.0]) == pytest.approx(0.0)


def test_opposite_vectors_are_minus_1() -> None:
    assert cosine_similarity([1.0, 2.0], [-1.0, -2.0]) == pytest.approx(-1.0)


def test_magnitude_does_not_matter_only_direction() -> None:
    # Same direction, 10x longer: still identical meaning to cosine similarity.
    assert cosine_similarity([1.0, 2.0, 3.0], [10.0, 20.0, 30.0]) == pytest.approx(1.0)


def test_different_dimensions_are_rejected() -> None:
    # pytest.raises passes only if the block raises ValueError with this message.
    with pytest.raises(ValueError, match="different dimensions"):
        cosine_similarity([1.0, 2.0], [1.0, 2.0, 3.0])


def test_zero_vector_is_rejected() -> None:
    with pytest.raises(ValueError, match="zero vector"):
        cosine_similarity([0.0, 0.0], [1.0, 1.0])


def test_empty_vectors_are_rejected() -> None:
    with pytest.raises(ValueError):
        cosine_similarity([], [])
