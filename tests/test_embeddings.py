import math

import pytest

from store_ai_starter.embeddings import HashingEmbeddingProvider


def test_deterministic_across_instances():
    first = HashingEmbeddingProvider()
    second = HashingEmbeddingProvider()
    assert first.embed("solar panels installation") == second.embed("solar panels installation")


def test_vector_is_normalized():
    vector = HashingEmbeddingProvider().embed("hello world")
    assert math.sqrt(sum(value * value for value in vector)) == pytest.approx(1.0)


def test_empty_text_returns_zero_vector():
    vector = HashingEmbeddingProvider().embed("")
    assert vector == [0.0] * 256


def test_dimensions_are_respected():
    provider = HashingEmbeddingProvider(dimensions=32)
    assert provider.dimensions == 32
    assert len(provider.embed("some text")) == 32


def test_invalid_dimensions_rejected():
    with pytest.raises(ValueError):
        HashingEmbeddingProvider(dimensions=0)


def test_similar_texts_have_higher_similarity_than_unrelated():
    provider = HashingEmbeddingProvider()
    solar = provider.embed("solar panel installation guide")
    panels = provider.embed("solar panels")
    batteries = provider.embed("battery storage bank")

    def cosine(left, right):
        return sum(a * b for a, b in zip(left, right))

    assert cosine(solar, panels) > cosine(solar, batteries)
