# ============================================================
# recommender.py
# Ye file data load karti hai, movies ko groups mein baantti hai
# aur recommendation deti hai.
# ============================================================

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.metrics import silhouette_score

DATA_PATH = "data/tmdb_5000_movies.csv"

# Ye genres ek column ban jaayenge (1 = hai, 0 = nahi)
GENRES = ["Action", "Comedy", "Drama", "Romance", "Thriller",
          "Horror", "Science Fiction", "Animation", "Crime", "Adventure"]


def load_movies():
    """CSV padh kar kaam ki movies wali table deta hai."""
    movies = pd.read_csv(DATA_PATH)

    # Jin movies ko bahut kam log ne rate kiya hai, unhe hata do
    movies = movies[movies["vote_count"] >= 10].reset_index(drop=True)

    # Genre columns banao
    for genre in GENRES:
        movies[genre] = movies["genres"].str.contains(genre).astype(int)

    return movies


def make_features(movies):
    """Movie ki 'pehchaan' numbers mein: genres + rating."""
    return movies[GENRES + ["vote_average"]].values


def cluster_movies(X, method="KMeans", n_groups=8):
    """Chune gaye method se movies ko groups mein baantta hai."""
    if method == "KMeans":
        model = KMeans(n_clusters=n_groups, n_init=10, random_state=42)
        return model.fit_predict(X)

    if method == "Hierarchical":
        model = AgglomerativeClustering(n_clusters=n_groups)
        return model.fit_predict(X)

    if method == "DBSCAN":
        # DBSCAN groups ki ginti khud karta hai. -1 matlab "kisi group mein nahi"
        # eps aur min_samples is data par test karke chune gaye hain
        model = DBSCAN(eps=0.8, min_samples=10)
        return model.fit_predict(X)

    raise ValueError(f"Unknown method: {method}")


def accuracy_score(X, groups):
    """Silhouette score: groups kitne alag hain (1 ke paas = acha)."""
    keep = groups != -1  # DBSCAN ka 'no group' hata do
    if len(set(groups[keep])) < 2:
        return None
    return float(silhouette_score(X[keep], groups[keep]))


def recommend(movies, title, n=5):
    """Us movie ke group ki baaki movies return karta hai."""
    row = movies[movies["title"].str.lower() == title.lower()]
    if row.empty:
        return None

    my_group = row["group"].iloc[0]
    if my_group == -1:
        return []  # DBSCAN ne is movie ko kisi group mein nahi rakha

    same = movies[(movies["group"] == my_group) & (movies["title"] != row["title"].iloc[0])]
    return same["title"].head(n).tolist()
def precision_at_k(movies, groups, k=10, sample_size=300, seed=42):
    """
    Precision@10: 1 movie ki 10 recommendations mein se kitni ek genre share karti hain.
    Har sample movie ka score nikal kar sabka average lete hain.
    """
    genre_matrix = movies[GENRES].values          # har movie ke genre (0/1)
    rng = np.random.RandomState(seed)
    picks = rng.choice(len(movies), size=min(sample_size, len(movies)), replace=False)

    scores = []
    for i in picks:
        if groups[i] == -1:                       # DBSCAN ki 'no group' movie skip
            continue
        same = np.where(groups == groups[i])[0]
        same = same[same != i][:k]                # apne group ki pehli k movies
        if len(same) == 0:
            continue
        shared = (genre_matrix[same] * genre_matrix[i]).sum(axis=1) > 0
        scores.append(shared.mean())

    return float(np.mean(scores)) if scores else None


def random_precision_at_k(movies, k=10, sample_size=300, seed=42):
    """Comparison ke liye: random movies chunne par Precision@10."""
    genre_matrix = movies[GENRES].values
    n = len(movies)
    rng = np.random.RandomState(seed)
    picks = rng.choice(n, size=min(sample_size, n), replace=False)

    scores = []
    for i in picks:
        others = rng.choice(np.delete(np.arange(n), i), size=k, replace=False)
        shared = (genre_matrix[others] * genre_matrix[i]).sum(axis=1) > 0
        scores.append(shared.mean())

    return float(np.mean(scores))