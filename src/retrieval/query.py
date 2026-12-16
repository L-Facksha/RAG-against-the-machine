from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion
from scipy.sparse import csr_matrix
from typing import cast

from src.retrieval.text import expand_identifiers


def vectorize_query(
    ques: str,
    victorizer: TfidfVectorizer | FeatureUnion,
) -> csr_matrix:
    """Expand identifiers and transform one query with a fitted vectorizer."""
    ques_vector = cast(
        csr_matrix,
        victorizer.transform([expand_identifiers(ques)]),
    )
    return ques_vector
