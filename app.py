# ============================================================
# app.py
# Streamlit web app. Run karne ke liye:
#   streamlit run app.py
# ============================================================

import streamlit as st
from recommender import (load_movies, make_features, cluster_movies, accuracy_score,
                         precision_at_k, random_precision_at_k, recommend)

# Page ka title
st.set_page_config(page_title="Movie Recommender", page_icon="🎬")
st.title("🎬 Movie Recommendation System")
st.write("Clustering (KMeans, DBSCAN, Hierarchical) se similar movies dhoondho.")


# Data ek hi baar load ho, isliye cache karte hain
@st.cache_data
def get_data():
    return load_movies()


# Random baseline ek hi baar nikaalte hain (comparison ke liye)
@st.cache_data
def get_random_baseline(_movies):
    return random_precision_at_k(_movies)


movies = get_data()
baseline = get_random_baseline(movies)

# Sidebar mein settings
st.sidebar.header("Settings")
method = st.sidebar.selectbox("Clustering method", ["KMeans", "DBSCAN", "Hierarchical"])
n_groups = st.sidebar.slider("Groups ki sankhya (KMeans/Hierarchical)", 2, 15, 8)

# Chune gaye method se groups banao
X = make_features(movies)
movies["group"] = cluster_movies(X, method=method, n_groups=n_groups)

# ---------- Accuracy section ----------
st.subheader("Accuracy")
silhouette = accuracy_score(X, movies["group"].values)
precision = precision_at_k(movies, movies["group"].values)

col1, col2, col3 = st.columns(3)
with col1:
    if silhouette is None:
        st.metric("Silhouette score", "N/A")
    else:
        st.metric("Silhouette score", f"{silhouette:.3f}",
                  help="1 ke paas = groups bahut alag hain")
with col2:
    if precision is None:
        st.metric("Precision@10", "N/A")
    else:
        st.metric("Precision@10", f"{precision:.3f}",
                  help="Recommended 10 movies mein se kitni ek genre share karti hain")
with col3:
    st.metric("Random baseline", f"{baseline:.3f}",
              help="Bina logic ke random movies ka Precision@10")

st.caption("Precision@10 genre-based hai, isliye thoda zyada dikh sakta hai. "
           "Random baseline se compare karke dekhein.")

# ---------- Recommendation section ----------
st.subheader("Recommendation")
title = st.selectbox("Movie chuno", sorted(movies["title"].unique()))

if st.button("Recommend karo"):
    result = recommend(movies, title)
    if result is None:
        st.error("Ye movie nahi mili.")
    elif len(result) == 0:
        st.info("Is movie ko DBSCAN ne kisi group mein nahi rakha. KMeans try karo.")
    else:
        st.success(f"'{title}' jaisi movies:")
        for name in result:
            st.write(f"- {name}")