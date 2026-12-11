import numpy as np


def ranking_similarity(similarity: np.ndarray) -> np.ndarray:
    """Return a descending list of relevant
    document indices for a single query."""
    if similarity.ndim == 1:
        return np.argsort(similarity)[::-1]
    if similarity.shape[0] == 1:
        return np.argsort(similarity[0])[::-1]
    return np.argsort(similarity, axis=1)[:, ::-1]


# index = load_index()
# vectorize_ques = vectorize_query(
#     "How to configure OpenAI server?", index['vectorizer'])
# similarity = calculate_similarity(vectorize_ques, index['tf_idf'])
# sorted_similarity = ranking_similarity(similarity)
# print(sorted_similarity)
# print(similarity[0][sorted_similarity])
# # sorted_similarity = sorted_similarity[0][::-1]
# # print(sorted_similarity)
# # print(similarity[0][sorted_similarity])
# print("argmax: ", np.argmax(similarity))

# print(similarity[0][1023])
# chunks = index['chunks']
# print(chunks[1023])
