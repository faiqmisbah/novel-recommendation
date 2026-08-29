from pathlib import Path
import pandas as pd
import numpy as np
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

APP_DIR = Path(__file__).resolve().parent
ARTIFACT_DIR = APP_DIR / "artifacts"

BOOKS_FILE = ARTIFACT_DIR / "books_app.csv"
INTERACTIONS_FILE = ARTIFACT_DIR / "interactions_app.csv.gz"
TFIDF_FILE = ARTIFACT_DIR / "tfidf_matrix.npz"
VECTORIZER_FILE = ARTIFACT_DIR / "tfidf_vectorizer.pkl"


@st.cache_data
def load_books():
    return pd.read_csv(BOOKS_FILE)


@st.cache_data
def load_interactions():
    return pd.read_csv(
        INTERACTIONS_FILE,
        compression="gzip"
    )


@st.cache_resource
def load_tfidf():
    from scipy.sparse import load_npz
    import joblib

    matrix = load_npz(TFIDF_FILE)
    vectorizer = joblib.load(VECTORIZER_FILE)
    return matrix, vectorizer


def normalize(values):
    values = np.asarray(values, dtype=float)

    if len(values) == 0:
        return values

    mn = np.nanmin(values)
    mx = np.nanmax(values)

    if not np.isfinite(mn) or not np.isfinite(mx):
        return np.zeros_like(values)

    if mx <= mn:
        return np.zeros_like(values)

    return (values - mn) / (mx - mn)


def recommend_hybrid(
    selected_book_ids,
    n_recommendations=10,
    alpha=0.90
):
    books = load_books()
    interactions = load_interactions()
    tfidf, _ = load_tfidf()

    selected_book_ids = [
        str(x) for x in selected_book_ids
    ]

    book_ids = books["book_id"].astype(str)

    valid = set(book_ids)

    selected_book_ids = [
        x for x in selected_book_ids
        if x in valid
    ]

    if not selected_book_ids:
        return pd.DataFrame()

    id_to_position = {
        book_id: i
        for i, book_id in enumerate(book_ids)
    }

    selected_positions = [
        id_to_position[x]
        for x in selected_book_ids
    ]

    # Content signal
    similarity = cosine_similarity(
        tfidf[selected_positions],
        tfidf
    )

    content_score = similarity.mean(
        axis=0
    )

    # Collaborative signal
    selected_rows = interactions[
        interactions["book_id"].astype(str).isin(
            selected_book_ids
        )
    ]

    if selected_rows.empty:
        cf_score = np.zeros(
            len(books)
        )
    else:
        users = selected_rows[
            "user_id"
        ].astype(str).unique()

        related = interactions[
            interactions["user_id"].astype(str).isin(
                users
            )
        ]

        related = related[
            ~related["book_id"].astype(str).isin(
                selected_book_ids
            )
        ]

        if related.empty:
            cf_score = np.zeros(
                len(books)
            )
        else:
            co = (
                related.assign(
                    book_id=related["book_id"].astype(str)
                )
                .groupby("book_id")["user_id"]
                .nunique()
            )

            popularity = (
                interactions.assign(
                    book_id=interactions["book_id"].astype(str)
                )
                .groupby("book_id")["user_id"]
                .nunique()
            )

            score = co / np.sqrt(
                popularity
                .reindex(co.index)
                .fillna(1)
            )

            score = (
                score / score.max()
                if score.max() > 0
                else score
            )

            score_map = score.to_dict()

            cf_score = np.array([
                score_map.get(
                    str(book_id),
                    0.0
                )
                for book_id in book_ids
            ])

    content_score = normalize(
        content_score
    )

    cf_score = normalize(
        cf_score
    )

    hybrid_score = (
        alpha * cf_score
        + (1 - alpha) * content_score
    )

    result = books.copy()

    result["cf_score"] = cf_score
    result["content_score"] = content_score
    result["hybrid_score"] = hybrid_score

    result = result[
        ~result["book_id"].astype(str).isin(
            selected_book_ids
        )
    ]

    result = result.sort_values(
        "hybrid_score",
        ascending=False
    ).head(
        n_recommendations
    )

    return result


def search_books(query, limit=20):
    books = load_books()

    query = str(query).strip().lower()

    if not query:
        return books.head(limit)

    title = (
        books["title"]
        .fillna("")
        .astype(str)
        .str.lower()
    )

    mask = title.str.contains(
        query,
        regex=False,
        na=False
    )

    return books[
        mask
    ].head(limit)


def selected_book_card(row):
    st.markdown(
        f"""
        **{row['title']}**

        {row.get('author', '')}
        """
    )
