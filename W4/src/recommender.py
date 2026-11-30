"""Week 04 Task 04: Content-Based Movie Recommendation Engine (TF-IDF + Cosine Similarity)."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def prepare_movies_dataframe(raw_csv: Path) -> pd.DataFrame:
    """Load raw TMDB movie CSV, deduplicate titles, clean text fields, and build metadata soup."""
    df = pd.read_csv(raw_csv)
    df_clean = (
        df.sort_values("vote_count", ascending=False)
        .drop_duplicates(subset=["title"], keep="first")
        .sort_index()
        .reset_index(drop=True)
    )

    for col in ["genres", "keywords", "overview", "tagline", "cast", "director"]:
        df_clean[col] = df_clean[col].fillna("").astype(str).str.strip()

    df_clean["release_year"] = pd.to_datetime(df_clean["release_date"], errors="coerce").dt.year
    df_clean["soup"] = (
        (df_clean["genres"] + " ") * 2
        + df_clean["keywords"]
        + " "
        + df_clean["overview"]
        + " "
        + df_clean["tagline"]
        + " "
        + df_clean["director"].str.replace(" ", "", regex=False)
    ).str.strip()
    return df_clean


class MovieRecommender:
    """TF-IDF + Cosine Similarity content-based movie recommender."""

    def __init__(self, movies_df: pd.DataFrame, max_features: int = 15000) -> None:
        self.movies = movies_df.reset_index(drop=True)
        self.vectorizer = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2),
            max_features=max_features,
            sublinear_tf=True,
        )
        self.tfidf_matrix = self.vectorizer.fit_transform(self.movies["soup"])
        self.cosine_sim = cosine_similarity(self.tfidf_matrix, self.tfidf_matrix)
        self.title_to_idx = {
            str(title).lower(): idx for idx, title in enumerate(self.movies["title"])
        }

    @classmethod
    def from_csv(cls, csv_path: Path) -> "MovieRecommender":
        """Build recommender directly from raw or cleaned movie CSV."""
        df = pd.read_csv(csv_path)
        if "soup" not in df.columns:
            df = prepare_movies_dataframe(csv_path)
        else:
            for col in ["genres", "keywords", "overview", "tagline", "cast", "director", "soup"]:
                if col in df.columns:
                    df[col] = df[col].fillna("").astype(str)
        return cls(df)

    def resolve_title(self, item_title: str) -> int:
        """Resolve exact (case-insensitive) or partial movie title to row index."""
        query = item_title.strip().lower()
        if not query:
            raise ValueError("Movie title query cannot be empty.")
        if query in self.title_to_idx:
            return self.title_to_idx[query]

        matches = self.movies[self.movies["title"].str.lower().str.contains(query, regex=False)]
        if matches.empty:
            raise ValueError(f"Movie '{item_title}' not found in dataset.")
        return int(matches.sort_values("vote_count", ascending=False).index[0])

    def recommend(self, item_title: str, top_n: int = 5) -> tuple[str, pd.DataFrame]:
        """Return matched movie title and top_n content-similar recommendations."""
        idx = self.resolve_title(item_title)
        matched_title = str(self.movies.loc[idx, "title"])

        sim_scores = sorted(enumerate(self.cosine_sim[idx]), key=lambda x: x[1], reverse=True)
        top_pairs = [(i, score) for i, score in sim_scores if i != idx][:top_n]
        top_indices = [i for i, _ in top_pairs]
        top_sims = [score for _, score in top_pairs]

        cols = [c for c in ["title", "genres", "director", "release_year", "vote_average", "overview"] if c in self.movies.columns]
        recs = self.movies.loc[top_indices, cols].copy()
        recs["similarity_score"] = np.round(top_sims, 4)
        return matched_title, recs.reset_index(drop=True)


_DEFAULT_RECOMMENDER: MovieRecommender | None = None


def recommend(item_title: str, top_n: int = 5) -> pd.DataFrame:
    """Reusable top-level query function returning top_n recommendations."""
    global _DEFAULT_RECOMMENDER
    if _DEFAULT_RECOMMENDER is None:
        root = Path(__file__).resolve().parent.parent
        clean_csv = root / "data" / "movies_clean.csv"
        raw_csv = root / "data" / "movies_raw.csv"
        _DEFAULT_RECOMMENDER = MovieRecommender.from_csv(clean_csv if clean_csv.exists() else raw_csv)
    _, recs = _DEFAULT_RECOMMENDER.recommend(item_title, top_n=top_n)
    return recs


def main() -> None:
    parser = argparse.ArgumentParser(description="Query content-based movie recommendations.")
    parser.add_argument("--title", type=str, default="The Dark Knight Rises", help="Seed movie title")
    parser.add_argument("--top-n", type=int, default=5, help="Number of recommendations")
    args = parser.parse_args()

    root = Path(__file__).resolve().parent.parent
    clean_csv = root / "data" / "movies_clean.csv"
    raw_csv = root / "data" / "movies_raw.csv"
    engine = MovieRecommender.from_csv(clean_csv if clean_csv.exists() else raw_csv)
    matched, recs = engine.recommend(args.title, top_n=args.top_n)

    print(f"Top {args.top_n} recommendations for '{matched}':")
    display_cols = [c for c in recs.columns if c != "overview"]
    print(recs[display_cols].to_string(index=False))


if __name__ == "__main__":
    main()
