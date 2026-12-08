"""Find the training posts most similar to a new post (used as few-shot examples for the LLM)."""
from collections import Counter

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.pipeline import make_union


class Retriever:
    def __init__(self, posts):
        """posts: DataFrame with columns 'Post' and 'labels' (the pool to search, e.g. the train split)."""
        self.posts = posts.reset_index(drop=True)
        self.vec = make_union(
            TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True),
            TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True),
        )
        self.X = self.vec.fit_transform(self.posts.Post)

    def search(self, text, k=5):
        """Return the k most similar posts as dicts: {'Post', 'labels', 'score'}. Skips an identical post."""
        sims = cosine_similarity(self.vec.transform([text]), self.X).ravel()
        hits = []
        for i in sims.argsort()[::-1]:
            if self.posts.Post[i] == text:      # never show the model the answer to its own question
                continue
            hits.append({"Post": self.posts.Post[i],
                         "labels": list(self.posts.labels[i]),
                         "score": round(float(sims[i]), 3)})
            if len(hits) == k:
                break
        return hits


def knn_predict(retriever, texts, k=5, min_votes=2):
    """Retrieval-only baseline: a label is predicted if at least `min_votes` of the k neighbours carry it."""
    preds = []
    for t in texts:
        votes = Counter(l for h in retriever.search(t, k) for l in h["labels"])
        labels = [l for l, v in votes.items() if v >= min_votes] or [votes.most_common(1)[0][0]]
        preds.append(sorted(labels))
    return preds
