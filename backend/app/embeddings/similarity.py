"""Cosine similarity: how alike two embedding vectors are.

A vector database (Pinecone) runs this exact calculation for us at scale.
Doing it by hand first shows there is no magic in "semantic search".
"""

# Standard math module: sumprod (dot product) and sqrt.
import math


def cosine_similarity(vector_a: list[float], vector_b: list[float]) -> float:
    """Return the cosine of the angle between two vectors (-1.0 to 1.0).

    Think of each embedding as an arrow in high-dimensional space; its
    DIRECTION encodes meaning. Cosine similarity compares only the direction:
      ~1.0  arrows point the same way   -> very similar meaning
      ~0.0  arrows are perpendicular    -> unrelated
      <0    arrows point apart          -> opposite (rare with text embeddings)
    It never compares the words themselves, which is why "MFA" can match
    "multi-factor authentication" even though they share no words.

    Formula: (A . B) / (|A| * |B|)
      A . B = dot product = sum of a_i * b_i
      |A|   = length of A = sqrt(sum of a_i^2)
    Dividing by the lengths removes the effect of magnitude, leaving direction.
    """
    if len(vector_a) != len(vector_b):
        # Different lengths almost always means vectors from different models,
        # and those can't be compared meaningfully at all.
        raise ValueError(
            f"Vectors have different dimensions: {len(vector_a)} vs {len(vector_b)}"
        )
    # An empty list is "falsy", so "not vector_a" is True for [].
    if not vector_a:
        raise ValueError("Vectors must not be empty")

    # sumprod(a, b) = a[0]*b[0] + a[1]*b[1] + ... (the dot product).
    dot_product = math.sumprod(vector_a, vector_b)
    # A vector's length = square root of its dot product with itself.
    length_a = math.sqrt(math.sumprod(vector_a, vector_a))
    length_b = math.sqrt(math.sumprod(vector_b, vector_b))

    if length_a == 0 or length_b == 0:
        # A zero vector has no direction, so the angle is undefined.
        raise ValueError("Cannot compute cosine similarity of a zero vector")

    return dot_product / (length_a * length_b)
