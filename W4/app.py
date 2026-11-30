"""Streamlit Web App for Content-Based Movie Recommendations (Week 04 Task 04)."""

from __future__ import annotations

from pathlib import Path
import sys

import streamlit as st

SRC_DIR = Path(__file__).resolve().parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from recommender import MovieRecommender  # noqa: E402


@st.cache_resource(show_spinner="Vectorizing movie corpus...")
def load_engine() -> MovieRecommender:
    data_dir = Path(__file__).resolve().parent / "data"
    clean_csv = data_dir / "movies_clean.csv"
    raw_csv = data_dir / "movies_raw.csv"
    return MovieRecommender.from_csv(clean_csv if clean_csv.exists() else raw_csv)


def main() -> None:
    st.set_page_config(page_title="Movie Recommendation Engine", page_icon="🎬", layout="wide")
    st.title("🎬 Content-Based Movie Recommendation System")
    st.caption("Powered by Scikit-Learn TF-IDF Vectorization & Cosine Similarity across 4,800 TMDB films.")

    engine = load_engine()
    titles = sorted(engine.movies["title"].tolist())

    col1, col2 = st.columns([3, 1])
    with col1:
        selected_title = st.selectbox("Select a movie you like:", titles, index=titles.index("Inception") if "Inception" in titles else 0)
    with col2:
        top_n = st.slider("Number of recommendations:", min_value=3, max_value=15, value=5)

    custom_query = st.text_input("Or type a custom title (exact or partial match):", value="")
    query_title = custom_query.strip() if custom_query.strip() else selected_title

    try:
        matched_title, recs = engine.recommend(query_title, top_n=top_n)
        seed_row = engine.movies[engine.movies["title"] == matched_title].iloc[0]

        st.subheader(f"Selected Film: {matched_title}")
        meta_parts = [
            f"**Genres:** {seed_row['genres'] or 'N/A'}",
            f"**Director:** {seed_row['director'] or 'N/A'}",
            f"**Year:** {int(seed_row['release_year']) if seed_row['release_year'] == seed_row['release_year'] else 'N/A'}",
            f"**Rating:** {seed_row['vote_average']}/10",
        ]
        st.markdown(" | ".join(meta_parts))
        if seed_row["overview"]:
            st.write(seed_row["overview"])

        st.divider()
        st.subheader(f"Top {top_n} Similar Movies")
        for rank, row in recs.iterrows():
            year_txt = int(row["release_year"]) if row["release_year"] == row["release_year"] else "N/A"
            with st.container(border=True):
                c1, c2 = st.columns([4, 1])
                with c1:
                    st.markdown(f"**#{rank + 1} — {row['title']}** ({year_txt})")
                    st.caption(f"Genres: {row['genres'] or 'N/A'} | Director: {row['director'] or 'N/A'} | Rating: {row['vote_average']}/10")
                    if "overview" in row and row["overview"]:
                        st.write(row["overview"])
                with c2:
                    st.metric("Cosine Similarity", f"{row['similarity_score']:.3f}")
    except ValueError as exc:
        st.warning(str(exc))


if __name__ == "__main__":
    main()
