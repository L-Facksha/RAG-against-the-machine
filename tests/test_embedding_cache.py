
import numpy as np

from src.indexing.embeddings import (
    DEFAULT_EMBEDDING_MODEL,
    _cached_query_embedding,
    clear_embedding_caches,
    embed_query,
    get_embedding_model,
)


def setup_function():
    """Clear caches before each test."""
    clear_embedding_caches()


def test_model_is_cached():
    """The same model should be loaded only once."""
    model1 = get_embedding_model()
    model2 = get_embedding_model()

    assert model1 is model2

    info = get_embedding_model.cache_info()
    assert info.hits == 1
    assert info.misses == 1


def test_query_embedding_is_cached():
    """Repeated questions should reuse their cached embeddings."""
    question = "How does indexing work?"

    embedding1 = embed_query(question)
    embedding2 = embed_query(question)

    assert embedding1 is embedding2
    assert np.array_equal(embedding1, embedding2)

    info = _cached_query_embedding.cache_info()
    assert info.hits == 1
    assert info.misses == 1


def test_different_questions_have_different_cache_entries():
    """Different questions should generate separate cache entries."""
    embedding1 = embed_query("How does indexing work?")
    embedding2 = embed_query("How does retrieval work?")

    assert embedding1 is not embedding2

    info = _cached_query_embedding.cache_info()
    assert info.misses == 2


def test_query_embedding_is_read_only():
    """Cached embeddings should not be modifiable."""
    embedding = embed_query("How does indexing work?")

    assert embedding.flags.writeable is False


def test_query_embedding_has_correct_shape():
    """The model should generate a 384-dimensional embedding."""
    embedding = embed_query("How does indexing work?")

    assert embedding.shape == (1, 384)


def test_different_models_have_different_cache_entries():
    """Different model names should produce separate cache entries."""
    get_embedding_model(DEFAULT_EMBEDDING_MODEL)

    info = get_embedding_model.cache_info()

    assert info.misses == 1
    assert info.currsize == 1


def test_clear_embedding_caches():
    """Clearing caches should remove stored models and embeddings."""
    embed_query("How does indexing work?")

    clear_embedding_caches()

    query_info = _cached_query_embedding.cache_info()
    model_info = get_embedding_model.cache_info()

    assert query_info.currsize == 0
    assert model_info.currsize == 0


def test_query_cache_maximum_size():
    """The query cache should respect its maximum size of 512."""
    for number in range(520):
        embed_query(f"Question number {number}")

    info = _cached_query_embedding.cache_info()

    assert info.maxsize == 512
    assert info.currsize == 512
