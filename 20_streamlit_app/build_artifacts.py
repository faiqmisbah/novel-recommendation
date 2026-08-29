from pathlib import Path
import sys
import pandas as pd
import numpy as np
import joblib

from sklearn.feature_extraction.text import TfidfVectorizer
from scipy.sparse import save_npz

BASE = Path(__file__).resolve().parent.parent
OUT = Path(__file__).resolve().parent / "artifacts"

OUT.mkdir(exist_ok=True)

# Locate corrected dataset automatically.
def find_file(filename):
    candidates = list(BASE.rglob(filename))
    if not candidates:
        raise FileNotFoundError(
            f"{filename} tidak ditemukan di {BASE}"
        )
    return sorted(
        candidates,
        key=lambda p: (
            0 if "06_dataset_final" in p.parts else 1,
            len(p.parts)
        )
    )[0]

interactions_path = find_file(
    "final_interactions_corrected.csv.gz"
)

books_path = find_file(
    "final_books_corrected.csv"
)

print("=" * 70)
print("20 - BUILD STREAMLIT ARTIFACTS")
print("=" * 70)

print("\nMembaca metadata buku...")
books = pd.read_csv(
    books_path
)

print(
    f"Books: {len(books):,}"
)

print("\nMembaca interactions...")
interactions = pd.read_csv(
    interactions_path,
    compression="gzip",
    usecols=lambda c: c in {
        "user_id",
        "book_id"
    }
)

print(
    f"Interactions: {len(interactions):,}"
)

# Standardize IDs.
books["book_id"] = (
    books["book_id"]
    .astype(str)
)

interactions["book_id"] = (
    interactions["book_id"]
    .astype(str)
)

interactions["user_id"] = (
    interactions["user_id"]
    .astype(str)
)

# Prepare display metadata.
title_col = (
    "title"
    if "title" in books.columns
    else None
)

author_col = None

for c in [
    "authors",
    "author"
]:
    if c in books.columns:
        author_col = c
        break

if title_col is None:
    books["title"] = books["book_id"]
else:
    books["title"] = (
        books[title_col]
        .fillna("")
        .astype(str)
    )

if author_col is not None:
    books["author"] = (
        books[author_col]
        .fillna("")
        .astype(str)
    )
else:
    books["author"] = ""

# Build content text.
text_cols = []

for c in [
    "title",
    "author",
    "popular_shelves",
    "genres",
    "genre"
]:
    if c in books.columns:
        text_cols.append(c)

books["_content_text"] = (
    books[text_cols]
    .fillna("")
    .astype(str)
    .agg(
        " ".join,
        axis=1
    )
)

print("\nMembangun TF-IDF...")
vectorizer = TfidfVectorizer(
    lowercase=True,
    min_df=2,
    max_features=80000,
    ngram_range=(1, 2)
)

tfidf = vectorizer.fit_transform(
    books["_content_text"]
)

print(
    f"TF-IDF shape: {tfidf.shape}"
)

# Save compact app metadata.
app_books = books[
    [
        "book_id",
        "title",
        "author"
    ]
].copy()

app_books.to_csv(
    OUT / "books_app.csv",
    index=False,
    encoding="utf-8-sig"
)

# Save only columns required by prototype.
interactions[
    [
        "user_id",
        "book_id"
    ]
].to_csv(
    OUT / "interactions_app.csv.gz",
    index=False,
    compression="gzip"
)

save_npz(
    OUT / "tfidf_matrix.npz",
    tfidf
)

joblib.dump(
    vectorizer,
    OUT / "tfidf_vectorizer.pkl"
)

# Paths report.
(OUT / "artifact_summary.txt").write_text(
    "\n".join([
        f"Source books: {books_path}",
        f"Source interactions: {interactions_path}",
        f"Books: {len(app_books):,}",
        f"Interactions: {len(interactions):,}",
        f"TF-IDF shape: {tfidf.shape}",
        "",
        "Artifacts:",
        "books_app.csv",
        "interactions_app.csv.gz",
        "tfidf_matrix.npz",
        "tfidf_vectorizer.pkl",
    ]),
    encoding="utf-8"
)

print("\n" + "=" * 70)
print("BUILD SELESAI")
print("=" * 70)
print(
    f"Output: {OUT}"
)

for p in sorted(OUT.iterdir()):
    if p.is_file():
        print(
            f"  - {p.name}"
        )
