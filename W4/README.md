# Week 04 Task 04 — Movie Recommendation System

This directory (`W4/`) contains the Week 04 Task 04 content-based movie recommendation system built with **Scikit-Learn TF-IDF**, **Cosine Similarity**, and a **Streamlit** interactive web app over **4,800** unique TMDB movies.

## Project Structure

```text
W4/
├── 04_movie_recommendation_system.ipynb   # Executed EDA, TF-IDF & similarity notebook
├── app.py                                 # Interactive Streamlit recommendation web app
├── data/
│   ├── movies_raw.csv                     # Raw TMDB dataset (4,803 x 24)
│   └── movies_clean.csv                   # Deduplicated & cleaned dataset (4,800 x 13)
├── outputs/
│   ├── 01_eda_movie_metadata.png          # Genres, ratings, years & plot word counts
│   ├── 02_tfidf_and_similarity_heatmap.png# Top 20 TF-IDF terms & similarity heatmap
│   ├── tfidf_vectorizer.joblib            # Fitted TfidfVectorizer (15,000 n-grams)
│   └── tfidf_matrix.joblib                # Sparse TF-IDF matrix (4,800 x 15,000)
├── src/
│   └── recommender.py                     # Reusable MovieRecommender & recommend() CLI
├── requirements.txt                       # Pinned Python dependencies
└── README.md
```

## How to Run

### 1. CLI Query (`recommend(item_title)`)

```powershell
.venv\Scripts\python.exe W4\src\recommender.py --title "The Dark Knight Rises" --top-n 5
```

### 2. Interactive Streamlit Web App

```powershell
.venv\Scripts\streamlit.exe run W4\app.py
```

### 3. Notebook

Open `W4/04_movie_recommendation_system.ipynb` with the `.venv` kernel.
