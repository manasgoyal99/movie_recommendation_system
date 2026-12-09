# 🎬 Movie Recommendation System

Clustering algorithms (KMeans, DBSCAN, Hierarchical) use karke similar movies
recommend karne wala Streamlit project.

## Dataset
TMDB 5000 Movies (`tmdb_5000_movies.csv`, 4803 movies).
Ise `data/` folder mein rakhna hai.

## Project Structure
```
movie_recommender/
├── data/
│   └── tmdb_5000_movies.csv   # dataset
├── recommender.py             # data load, clustering, accuracy, recommendation
├── app.py                     # Streamlit web app
├── requirements.txt           # libraries ki list
└── README.md                  # ye file
```

## Setup
```bash
pip install -r requirements.txt
```

## Run karo
```bash
streamlit run app.py
```
Browser mein `http://localhost:8501` khul jayega.

## Kaise kaam karta hai
1. Dataset se sirf wahi movies lee jinke `vote_count` >= 10 hain.
2. Har genre ke liye ek column banaya (1 = hai, 0 = nahi), aur `vote_average` joda.
3. Clustering se movies ko groups mein baanta.
4. Silhouette score se groups ki quality check ki.
5. Movie chunne par usi group ki movies recommend ki.

## Accuracy ke baare mein
- **Silhouette score** (-1 se 1): groups kitne alag hain. Jitna bada, utna acha.
- Clustering mein sahi "accuracy" nahi hoti, kyunki dataset mein sahi group ka label nahi hota.

## Limitations
- Recommendation sirf genre aur rating par based hai, movie ki story par nahi.
- DBSCAN kuch movies ko kisi group mein nahi rakhta.