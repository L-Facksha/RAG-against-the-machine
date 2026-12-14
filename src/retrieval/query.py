from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion

from src.retrieval.text import expand_identifiers


def vectorize_query(
    ques: str,
    victorizer: TfidfVectorizer | FeatureUnion,
):
    """Expand identifiers and transform one query with a fitted vectorizer."""
    ques_vector = victorizer.transform([expand_identifiers(ques)])
    return ques_vector
