from pathlib import Path
import pandas as pd
import numpy as np
import re
import warnings

warnings.filterwarnings("ignore")

# ============================================================
# 19B - HYBRID RECOMMENDER PROTOTYPE (ROBUST PATH VERSION)
# ============================================================
# Perbaikan dari 19:
# - otomatis mencari dataset corrected di seluruh project
# - tidak mengasumsikan dataset_final langsung berada di root
# - memberi lokasi file yang ditemukan
# - membuat prototype tanpa training ulang
#
# INPUT yang dicari:
#   final_interactions_corrected.csv.gz
#   final_books_corrected.csv
#
# OUTPUT:
#   19_recommender_prototype/
#       README_prototype.txt
#       prototype_paths.txt
#
# Tidak melakukan:
# - training ulang
# - evaluasi ulang
# - membaca raw 55M interactions
# ============================================================

BASE = Path(__file__).resolve().parent
OUT_DIR = BASE / "19_recommender_prototype"
OUT_DIR.mkdir(exist_ok=True)

INTERACTION_NAME = "final_interactions_corrected.csv.gz"
BOOK_NAME = "final_books_corrected.csv"


def find_file(filename):
    """Cari file secara rekursif di project."""
    candidates = list(
        BASE.rglob(filename)
    )

    # Hindari folder output prototype jika suatu saat ada copy.
    candidates = [
        p for p in candidates
        if OUT_DIR not in p.parents
    ]

    if not candidates:
        return None

    # Prioritaskan path yang mengandung dataset_final.
    candidates.sort(
        key=lambda p: (
            0 if "dataset_final" in p.parts else 1,
            len(p.parts),
            str(p).lower()
        )
    )

    return candidates[0]


def locate_data():
    interactions = find_file(
        INTERACTION_NAME
    )

    books = find_file(
        BOOK_NAME
    )

    print("\nPencarian dataset:")
    print(
        f"  {INTERACTION_NAME}:"
    )

    if interactions:
        print(
            f"    DITEMUKAN -> {interactions}"
        )
    else:
        print(
            "    TIDAK DITEMUKAN"
        )

    print(
        f"  {BOOK_NAME}:"
    )

    if books:
        print(
            f"    DITEMUKAN -> {books}"
        )
    else:
        print(
            "    TIDAK DITEMUKAN"
        )

    if interactions is None:
        # Beri daftar kandidat agar mudah debugging.
        candidates = list(
            BASE.rglob("*interactions*.csv*")
        )

        print(
            "\nFile interaction yang ditemukan:"
        )

        if candidates:
            for p in candidates[:30]:
                print(
                    f"  - {p}"
                )
        else:
            print(
                "  Tidak ada file interaction yang cocok."
            )

        raise FileNotFoundError(
            "\nfinal_interactions_corrected.csv.gz tidak ditemukan "
            "di dalam project novel-recommender."
        )

    if books is None:
        candidates = list(
            BASE.rglob("*books*.csv*")
        )

        print(
            "\nFile metadata buku yang ditemukan:"
        )

        if candidates:
            for p in candidates[:30]:
                print(
                    f"  - {p}"
                )
        else:
            print(
                "  Tidak ada file metadata buku yang cocok."
            )

        raise FileNotFoundError(
            "\nfinal_books_corrected.csv tidak ditemukan "
            "di dalam project novel-recommender."
        )

    return interactions, books


def find_col(df, candidates):
    exact = {
        str(c).strip().lower(): c
        for c in df.columns
    }

    for c in candidates:
        if c.lower() in exact:
            return exact[c.lower()]

    for col in df.columns:
        name = str(col).strip().lower()
        for c in candidates:
            if c.lower() in name:
                return col

    return None


def load_data():
    interaction_path, book_path = locate_data()

    interactions = pd.read_csv(
        interaction_path,
        compression="gzip"
    )

    books = pd.read_csv(
        book_path
    )

    user_col = find_col(
        interactions,
        [
            "user_id",
            "user"
        ]
    )

    item_col = find_col(
        interactions,
        [
            "book_id",
            "item_id",
            "book"
        ]
    )

    book_id_col = find_col(
        books,
        [
            "book_id",
            "item_id",
            "book"
        ]
    )

    if user_col is None:
        raise ValueError(
            "Kolom user_id tidak ditemukan pada interactions."
        )

    if item_col is None:
        raise ValueError(
            "Kolom book_id/item_id tidak ditemukan pada interactions."
        )

    if book_id_col is None:
        raise ValueError(
            "Kolom book_id/item_id tidak ditemukan pada metadata."
        )

    interactions = interactions.rename(
        columns={
            user_col: "user_id",
            item_col: "book_id"
        }
    )

    books = books.rename(
        columns={
            book_id_col: "book_id"
        }
    )

    interactions["user_id"] = (
        interactions["user_id"]
        .astype(str)
    )

    interactions["book_id"] = (
        interactions["book_id"]
        .astype(str)
    )

    books["book_id"] = (
        books["book_id"]
        .astype(str)
    )

    return interactions, books, interaction_path, book_path


def build_book_text(books):
    cols = []

    for candidates in [
        ["title"],
        ["authors", "author"],
        [
            "popular_shelves",
            "genres",
            "genre"
        ]
    ]:
        col = find_col(
            books,
            candidates
        )

        if col is not None:
            cols.append(col)

    if not cols:
        books["_content_text"] = ""
        return books

    books["_content_text"] = (
        books[cols]
        .fillna("")
        .astype(str)
        .agg(
            " ".join,
            axis=1
        )
    )

    return books


def search_books(
    query,
    limit=10
):
    """
    Cari buku berdasarkan title.
    """

    _, books, _, _ = load_data()

    title_col = find_col(
        books,
        ["title"]
    )

    author_col = find_col(
        books,
        ["authors", "author"]
    )

    if title_col is None:
        return pd.DataFrame()

    q = str(query).strip().lower()

    if not q:
        result = books.head(
            limit
        ).copy()
    else:
        title = (
            books[title_col]
            .fillna("")
            .astype(str)
            .str.lower()
        )

        mask = title.str.contains(
            re.escape(q),
            regex=True,
            na=False
        )

        result = books[
            mask
        ].head(
            limit
        ).copy()

    result["book_id"] = (
        result["book_id"].astype(str)
    )

    result["title"] = (
        result[title_col]
        .fillna("")
        .astype(str)
    )

    if author_col is not None:
        result["author"] = (
            result[author_col]
            .fillna("")
            .astype(str)
        )
    else:
        result["author"] = ""

    return result[
        [
            "book_id",
            "title",
            "author"
        ]
    ]


def normalize(x):
    x = np.asarray(
        x,
        dtype=float
    )

    if len(x) == 0:
        return x

    mn = np.nanmin(x)
    mx = np.nanmax(x)

    if not np.isfinite(mn) or not np.isfinite(mx):
        return np.zeros_like(x)

    if mx <= mn:
        return np.zeros_like(x)

    return (
        x - mn
    ) / (
        mx - mn
    )


def content_signal(
    books,
    selected_ids
):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity

    vectorizer = TfidfVectorizer(
        lowercase=True,
        min_df=2,
        max_features=80000,
        ngram_range=(1, 2)
    )

    matrix = vectorizer.fit_transform(
        books["_content_text"]
    )

    position = {
        bid: i
        for i, bid in enumerate(
            books["book_id"]
        )
    }

    positions = [
        position[x]
        for x in selected_ids
        if x in position
    ]

    if not positions:
        return np.zeros(
            len(books)
        )

    similarity = cosine_similarity(
        matrix[positions],
        matrix
    )

    return similarity.mean(
        axis=0
    )


def collaborative_signal(
    interactions,
    books,
    selected_ids
):
    """
    Collaborative signal berbasis co-occurrence.
    Ini dipakai untuk prototype, bukan retraining model penelitian.
    """

    selected_ids = set(
        str(x)
        for x in selected_ids
    )

    selected = interactions[
        interactions["book_id"].isin(
            selected_ids
        )
    ]

    if selected.empty:
        return np.zeros(
            len(books)
        )

    users = selected[
        "user_id"
    ].unique()

    related = interactions[
        interactions["user_id"].isin(
            users
        )
    ]

    related = related[
        ~related["book_id"].isin(
            selected_ids
        )
    ]

    if related.empty:
        return np.zeros(
            len(books)
        )

    co = (
        related.groupby(
            "book_id"
        )["user_id"]
        .nunique()
    )

    popularity = (
        interactions.groupby(
            "book_id"
        )["user_id"]
        .nunique()
    )

    score = (
        co
        / np.sqrt(
            popularity
            .reindex(
                co.index
            )
            .fillna(1)
        )
    )

    score = (
        score
        / score.max()
        if score.max() > 0
        else score
    )

    score_map = score.to_dict()

    return np.array([
        score_map.get(
            bid,
            0.0
        )
        for bid in books["book_id"]
    ])


def recommend_hybrid(
    selected_book_ids,
    n_recommendations=10,
    alpha=0.90
):
    """
    Menghasilkan Top-N Hybrid Recommendations.

    Hybrid:
        0.90 * Collaborative
        +
        0.10 * Content

    selected_book_ids:
        list berisi 1-5 book_id.

    Return:
        DataFrame.
    """

    if not selected_book_ids:
        raise ValueError(
            "Pilih minimal satu novel."
        )

    selected_ids = [
        str(x)
        for x in selected_book_ids
    ]

    interactions, books, _, _ = load_data()

    books = build_book_text(
        books
    )

    valid_ids = set(
        books["book_id"]
    )

    selected_ids = [
        x for x in selected_ids
        if x in valid_ids
    ]

    if not selected_ids:
        raise ValueError(
            "Book ID yang dipilih tidak ditemukan."
        )

    cf = collaborative_signal(
        interactions,
        books,
        selected_ids
    )

    cb = content_signal(
        books,
        selected_ids
    )

    cf = normalize(
        cf
    )

    cb = normalize(
        cb
    )

    hybrid = (
        alpha * cf
        + (1 - alpha) * cb
    )

    result = books.copy()

    result["cf_score"] = cf
    result["content_score"] = cb
    result["hybrid_score"] = hybrid

    result = result[
        ~result["book_id"].isin(
            selected_ids
        )
    ]

    result = result.sort_values(
        "hybrid_score",
        ascending=False
    )

    result = result.head(
        n_recommendations
    ).copy()

    title_col = find_col(
        result,
        ["title"]
    )

    author_col = find_col(
        result,
        ["authors", "author"]
    )

    result["title"] = (
        result[title_col]
        .fillna("")
        .astype(str)
        if title_col is not None
        else ""
    )

    result["author"] = (
        result[author_col]
        .fillna("")
        .astype(str)
        if author_col is not None
        else ""
    )

    return result[
        [
            "book_id",
            "title",
            "author",
            "hybrid_score",
            "cf_score",
            "content_score"
        ]
    ]


def main():

    print("=" * 70)
    print("19B - HYBRID RECOMMENDER PROTOTYPE")
    print("=" * 70)

    print(
        "\nVersi ini otomatis mencari dataset."
    )

    interactions, books, interaction_path, book_path = (
        load_data()
    )

    print("\nDataset berhasil ditemukan:")
    print(
        f"  Interactions: {interaction_path}"
    )
    print(
        f"  Books       : {book_path}"
    )

    print("\nStatistik:")
    print(
        f"  Interactions : {len(interactions):,}"
    )
    print(
        f"  Users        : "
        f"{interactions['user_id'].nunique():,}"
    )
    print(
        f"  Books        : "
        f"{books['book_id'].nunique():,}"
    )

    print("\nContoh pencarian 'Harry':")

    sample = search_books(
        "Harry",
        limit=5
    )

    if sample.empty:
        print(
            "  Tidak ditemukan."
        )
    else:
        print(
            sample.to_string(
                index=False
            )
        )

    # Simpan lokasi aktual dataset.
    (
        OUT_DIR /
        "prototype_paths.txt"
    ).write_text(
        "\n".join([
            f"Interactions: {interaction_path}",
            f"Books: {book_path}"
        ]),
        encoding="utf-8"
    )

    readme = """19B - HYBRID RECOMMENDER PROTOTYPE

Versi robust path.

Script otomatis mencari:
- final_interactions_corrected.csv.gz
- final_books_corrected.csv

di seluruh folder project novel-recommender.

Prototype menerima beberapa novel pilihan user dan
menghasilkan Top-N rekomendasi.

Hybrid:
    alpha = 0.90

    Hybrid Score =
        0.90 * Collaborative Signal
        + 0.10 * Content Signal

Collaborative signal:
co-occurrence user-item dari dataset final.

Content signal:
TF-IDF metadata buku.

PENTING:
- Tidak training ulang model penelitian.
- Tidak membaca raw 55M interactions.
- Tidak mengubah dataset.
- Tidak melakukan evaluasi ulang.

Fungsi utama:
    search_books(query, limit=10)
    recommend_hybrid(
        selected_book_ids,
        n_recommendations=10,
        alpha=0.90
    )

Tahap berikutnya:
20 - Streamlit App
"""

    (
        OUT_DIR /
        "README_prototype.txt"
    ).write_text(
        readme,
        encoding="utf-8"
    )

    print("\n" + "=" * 70)
    print("19B SELESAI")
    print("=" * 70)

    print(
        f"Output: {OUT_DIR}"
    )

    print(
        "\nDataset TIDAK dipindahkan."
    )

    print(
        "Dataset TIDAK diubah."
    )


if __name__ == "__main__":
    main()
