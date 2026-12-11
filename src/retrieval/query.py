from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion

from src.retrieval.text import expand_identifiers


def vectorize_query(
    ques: str,
    victorizer: TfidfVectorizer | FeatureUnion,
):
    ques_vector = victorizer.transform([expand_identifiers(ques)])
    return ques_vector


# index = load_index()
# print(index.keys())
# print(vectorize_query("what's ur name", index['vectorizer']))
