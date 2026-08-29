import csv
import gzip
import json
import math
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors


# ============================================================
# 10 - CONTENT-BASED FILTERING
# ============================================================
#
# Input:
#   06_dataset_final/final_books_corrected.csv
#   07_train_test_split/train.csv.gz
#   07_train_test_split/test.csv.gz
#   07_train_test_split/cold_start_corrected/
#       known_1.csv.gz
#       known_3.csv.gz
#       known_5.csv.gz
#
# Output:
#   10_content_based/
#       content_book_mapping.csv
#       content_neighbors.csv
#       cb_recommendations_top10.csv.gz
#       cb_metrics.csv
#       cb_cold_start_metrics.csv
#       feature_summary.csv
#       README_cb.txt
#
# Model:
#   TF-IDF content representation
#   Cosine similarity
#
# Content fields are detected automatically from metadata.
# Preferred fields:
#   title, author, genres/categories, description,
#   tags/shelves/subjects
#
# User profile:
#   Weighted aggregation of content similarity from books
#   the user has rated in the available profile.
#
# Standard:
#   full TRAIN profile -> TEST
#
# Cold-start:
#   known_1 / known_3 / known_5 -> SAME TEST
#
# Important:
#   Test ratings are NEVER used to construct content features,
#   item similarity, or user profiles.
# ============================================================


BASE_DIR = Path(__file__).resolve().parent

DATASET_DIR = BASE_DIR / "06_dataset_final"
SPLIT_DIR = BASE_DIR / "07_train_test_split"
COLD_DIR = SPLIT_DIR / "cold_start_corrected"

OUTPUT_DIR = BASE_DIR / "10_content_based"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

BOOKS_FILE = DATASET_DIR / "final_books_corrected.csv"
TRAIN_FILE = SPLIT_DIR / "train.csv.gz"
TEST_FILE = SPLIT_DIR / "test.csv.gz"

COLD_FILES = {
    1: COLD_DIR / "known_1.csv.gz",
    3: COLD_DIR / "known_3.csv.gz",
    5: COLD_DIR / "known_5.csv.gz",
}

TOP_KS = [5, 10]

# Nearest content neighbors retained per book.
N_NEIGHBORS = 100

# TF-IDF settings chosen to keep the representation manageable
# for ~62k books.
MAX_FEATURES = 100_000
MIN_DF = 2
MAX_DF = 0.95
NGRAM_RANGE = (1, 2)


def normalize_text(value):
    if value is None:
        return ""

    if isinstance(value, (list, tuple, set)):
        return " ".join(
            normalize_text(x)
            for x in value
        )

    if isinstance(value, dict):
        return " ".join(
            f"{normalize_text(k)} {normalize_text(v)}"
            for k, v in value.items()
        )

    text = str(value).strip()

    if not text:
        return ""

    # Metadata sometimes stores lists/dicts as JSON strings.
    if (
        (text.startswith("[") and text.endswith("]"))
        or (text.startswith("{") and text.endswith("}"))
    ):
        try:
            parsed = json.loads(text)
            return normalize_text(parsed)
        except Exception:
            pass

    return text


def find_column(fieldnames, candidates):
    lower_map = {
        str(x).strip().lower(): x
        for x in fieldnames
    }

    for candidate in candidates:
        if candidate.lower() in lower_map:
            return lower_map[candidate.lower()]

    # Fuzzy fallback.
    for field in fieldnames:
        low = str(field).lower()

        for candidate in candidates:
            if candidate.lower() in low:
                return field

    return None


def load_books():
    print("\n" + "=" * 70)
    print("1. MEMBACA BOOK METADATA")
    print("=" * 70)

    if not BOOKS_FILE.exists():
        raise FileNotFoundError(
            f"Book metadata tidak ditemukan:\n{BOOKS_FILE}"
        )

    books = {}
    feature_columns = {}

    with BOOKS_FILE.open(
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as f:

        reader = csv.DictReader(f)

        fieldnames = reader.fieldnames or []

        book_id_col = find_column(
            fieldnames,
            [
                "book_id",
                "id",
                "bookid",
            ]
        )

        if book_id_col is None:
            raise ValueError(
                "Kolom book_id tidak ditemukan pada "
                "final_books_corrected.csv"
            )

        feature_columns["title"] = find_column(
            fieldnames,
            ["title", "book_title", "name"]
        )

        feature_columns["author"] = find_column(
            fieldnames,
            [
                "author",
                "authors",
                "author_name",
                "primary_author",
            ]
        )

        feature_columns["genre"] = find_column(
            fieldnames,
            [
                "genres",
                "genre",
                "categories",
                "category",
                "shelves",
                "bookshelves",
                "subjects",
                "tags",
            ]
        )

        feature_columns["description"] = find_column(
            fieldnames,
            [
                "description",
                "summary",
                "synopsis",
                "blurb",
            ]
        )

        print("Kolom metadata yang terdeteksi:")
        for key, value in feature_columns.items():
            print(f"  {key:<12}: {value}")

        for row in reader:
            book_id = normalize_text(
                row.get(book_id_col, "")
            )

            if not book_id:
                continue

            books[book_id] = row

    print(f"\nBooks loaded: {len(books):,}")

    available = [
        key
        for key, value in feature_columns.items()
        if value is not None
    ]

    if not available:
        raise ValueError(
            "Tidak ada kolom content metadata yang dapat digunakan."
        )

    return books, book_id_col, feature_columns


def build_content_text(books, feature_columns):
    print("\n" + "=" * 70)
    print("2. MEMBANGUN CONTENT TEXT")
    print("=" * 70)

    book_ids = sorted(books)

    documents = []

    field_weights = {
        "title": 4,
        "author": 2,
        "genre": 3,
        "description": 1,
    }

    field_counts = CounterLike()

    for book_id in book_ids:
        row = books[book_id]
        parts = []

        for field_name, weight in field_weights.items():
            column = feature_columns.get(field_name)

            if column is None:
                continue

            value = normalize_text(
                row.get(column, "")
            )

            if not value:
                continue

            field_counts[field_name] += 1

            # Repeating short metadata gives it greater influence
            # without creating separate feature models.
            parts.append(
                (" " + value) * weight
            )

        documents.append(
            " ".join(parts)
        )

    nonempty = sum(
        bool(x.strip())
        for x in documents
    )

    print(f"Books                : {len(book_ids):,}")
    print(f"Non-empty documents  : {nonempty:,}")

    for field_name in field_weights:
        print(
            f"Books with {field_name:<11}: "
            f"{field_counts[field_name]:,}"
        )

    return book_ids, documents


class CounterLike:
    def __init__(self):
        self.data = defaultdict(int)

    def __getitem__(self, key):
        return self.data[key]

    def __setitem__(self, key, value):
        self.data[key] = value

    def __iter__(self):
        return iter(self.data)

    def items(self):
        return self.data.items()


def build_tfidf(book_ids, documents):
    print("\n" + "=" * 70)
    print("3. MEMBANGUN TF-IDF")
    print("=" * 70)

    vectorizer = TfidfVectorizer(
        lowercase=True,
        strip_accents="unicode",
        stop_words="english",
        ngram_range=NGRAM_RANGE,
        min_df=MIN_DF,
        max_df=MAX_DF,
        max_features=MAX_FEATURES,
        sublinear_tf=True,
    )

    start = time.time()

    matrix = vectorizer.fit_transform(documents)

    elapsed = (
        time.time() - start
    ) / 60

    print(
        f"TF-IDF selesai dalam "
        f"{elapsed:.2f} menit"
    )

    print(
        f"Matrix shape : "
        f"{matrix.shape[0]:,} books x "
        f"{matrix.shape[1]:,} features"
    )

    print(
        f"Non-zero     : "
        f"{matrix.nnz:,}"
    )

    print(
        f"Vocabulary   : "
        f"{len(vectorizer.vocabulary_):,}"
    )

    feature_summary = (
        OUTPUT_DIR /
        "feature_summary.csv"
    )

    with feature_summary.open(
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as f:

        writer = csv.writer(f)

        writer.writerow([
            "parameter",
            "value"
        ])

        writer.writerows([
            ("n_books", matrix.shape[0]),
            ("n_features", matrix.shape[1]),
            ("non_zero_values", matrix.nnz),
            ("max_features", MAX_FEATURES),
            ("min_df", MIN_DF),
            ("max_df", MAX_DF),
            ("ngram_min", NGRAM_RANGE[0]),
            ("ngram_max", NGRAM_RANGE[1]),
            ("stop_words", "english"),
        ])

    print(
        f"Feature summary: "
        f"{feature_summary}"
    )

    return matrix, vectorizer


def build_neighbors(matrix, book_ids):
    print("\n" + "=" * 70)
    print("4. MEMBANGUN CONTENT SIMILARITY")
    print("=" * 70)

    n_books = matrix.shape[0]

    n_query = min(
        N_NEIGHBORS + 1,
        n_books
    )

    model = NearestNeighbors(
        n_neighbors=n_query,
        metric="cosine",
        algorithm="brute",
        n_jobs=-1,
    )

    start = time.time()

    model.fit(matrix)

    distances, indices = model.kneighbors(
        matrix,
        return_distance=True
    )

    elapsed = (
        time.time() - start
    ) / 60

    print(
        f"Content similarity selesai "
        f"dalam {elapsed:.2f} menit"
    )

    neighbors = {}

    for item_idx in range(n_books):
        current = []

        for distance, neighbor_idx in zip(
            distances[item_idx],
            indices[item_idx]
        ):
            if neighbor_idx == item_idx:
                continue

            similarity = 1.0 - float(distance)

            if similarity <= 0:
                continue

            current.append(
                (
                    neighbor_idx,
                    similarity
                )
            )

            if len(current) >= N_NEIGHBORS:
                break

        neighbors[item_idx] = current

    mapping_path = (
        OUTPUT_DIR /
        "content_book_mapping.csv"
    )

    with mapping_path.open(
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=[
                "book_index",
                "book_id",
            ]
        )

        writer.writeheader()

        for index, book_id in enumerate(book_ids):
            writer.writerow({
                "book_index": index,
                "book_id": book_id,
            })

    neighbor_path = (
        OUTPUT_DIR /
        "content_neighbors.csv"
    )

    with neighbor_path.open(
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=[
                "book_id",
                "neighbor_book_id",
                "similarity",
            ]
        )

        writer.writeheader()

        for item_idx, item_neighbors in neighbors.items():
            for neighbor_idx, similarity in item_neighbors:
                writer.writerow({
                    "book_id": book_ids[item_idx],
                    "neighbor_book_id": book_ids[neighbor_idx],
                    "similarity": round(
                        similarity,
                        6
                    ),
                })

    print(f"Mapping    : {mapping_path}")
    print(f"Neighbors  : {neighbor_path}")

    return neighbors


def load_interactions(path):
    if not path.exists():
        raise FileNotFoundError(
            f"File tidak ditemukan:\n{path}"
        )

    user_items = defaultdict(dict)
    total = 0

    with gzip.open(
        path,
        "rt",
        encoding="utf-8"
    ) as f:

        reader = csv.DictReader(f)

        for row in reader:
            user_id = str(
                row["user_id"]
            ).strip()

            book_id = str(
                row["book_id"]
            ).strip()

            if not user_id or not book_id:
                continue

            user_items[user_id][book_id] = float(
                row["rating"]
            )

            total += 1

    return user_items, total


def load_test_items():
    print("\n" + "=" * 70)
    print("5. MEMBACA TEST SET")
    print("=" * 70)

    test_items, total = load_interactions(
        TEST_FILE
    )

    # Convert values to sets for evaluation.
    test_sets = {
        user_id: set(items)
        for user_id, items in test_items.items()
    }

    print(f"Test interactions : {total:,}")
    print(f"Test users        : {len(test_sets):,}")

    return test_sets


def load_known(k):
    path = COLD_FILES[k]

    known, total = load_interactions(
        path
    )

    print(
        f"K={k}: users={len(known):,}, "
        f"known interactions={total:,}"
    )

    return known


def recommend_for_user(
    profile,
    neighbors,
    book_to_idx,
    idx_to_book,
    top_n=10,
):
    """
    Content-based user profile.

    Each known book contributes:
        similarity(book, candidate) * rating_weight

    Rating is centered around the neutral midpoint 3:
        rating_weight = max(rating - 3, 0.1)

    This prevents a low rating from strongly promoting similar
    books while still allowing the item to contribute slightly.
    """

    known_books = set(profile)

    scores = defaultdict(float)

    for book_id, rating in profile.items():
        source_idx = book_to_idx.get(book_id)

        if source_idx is None:
            continue

        # Rating 3 is neutral; 4-5 strengthen preference.
        rating_weight = max(
            float(rating) - 3.0,
            0.1
        )

        for neighbor_idx, similarity in neighbors.get(
            source_idx,
            []
        ):
            candidate_id = idx_to_book[
                neighbor_idx
            ]

            if candidate_id in known_books:
                continue

            scores[candidate_id] += (
                similarity *
                rating_weight
            )

    if not scores:
        return []

    ranked = sorted(
        scores.items(),
        key=lambda x: (
            -x[1],
            x[0],
        )
    )

    return [
        book_id
        for book_id, _ in ranked[:top_n]
    ]


def precision_at_k(recommended, relevant, k):
    top = recommended[:k]

    if not top:
        return 0.0

    hits = sum(
        book_id in relevant
        for book_id in top
    )

    return hits / k


def recall_at_k(recommended, relevant, k):
    if not relevant:
        return 0.0

    top = recommended[:k]

    hits = sum(
        book_id in relevant
        for book_id in top
    )

    return hits / len(relevant)


def ndcg_at_k(recommended, relevant, k):
    if not relevant:
        return 0.0

    dcg = 0.0

    for rank, book_id in enumerate(
        recommended[:k],
        start=1
    ):
        if book_id in relevant:
            dcg += (
                1.0 /
                math.log2(rank + 1)
            )

    ideal_hits = min(
        len(relevant),
        k
    )

    idcg = sum(
        1.0 /
        math.log2(rank + 1)
        for rank in range(
            1,
            ideal_hits + 1
        )
    )

    return (
        dcg / idcg
        if idcg
        else 0.0
    )


def evaluate(
    label,
    profiles,
    test_items,
    neighbors,
    book_to_idx,
    idx_to_book,
    save_recommendations=False,
):
    print("\n" + "=" * 70)
    print(f"EVALUASI CONTENT-BASED: {label}")
    print("=" * 70)

    sums = {
        5: {
            "precision": 0.0,
            "recall": 0.0,
            "ndcg": 0.0,
        },
        10: {
            "precision": 0.0,
            "recall": 0.0,
            "ndcg": 0.0,
        },
    }

    evaluated_users = 0

    recommendation_path = (
        OUTPUT_DIR /
        "cb_recommendations_top10.csv.gz"
        if save_recommendations
        else None
    )

    recommendation_file = None
    recommendation_writer = None

    if save_recommendations:
        recommendation_file = gzip.open(
            recommendation_path,
            "wt",
            encoding="utf-8",
            newline=""
        )

        recommendation_writer = csv.DictWriter(
            recommendation_file,
            fieldnames=[
                "user_id",
                "rank",
                "book_id",
            ]
        )

        recommendation_writer.writeheader()

    for user_id in sorted(test_items):
        if user_id not in profiles:
            continue

        relevant = test_items[user_id]
        profile = profiles[user_id]

        recommended = recommend_for_user(
            profile,
            neighbors,
            book_to_idx,
            idx_to_book,
            top_n=10,
        )

        if save_recommendations:
            for rank, book_id in enumerate(
                recommended,
                start=1
            ):
                recommendation_writer.writerow({
                    "user_id": user_id,
                    "rank": rank,
                    "book_id": book_id,
                })

        evaluated_users += 1

        for k in TOP_KS:
            sums[k]["precision"] += precision_at_k(
                recommended,
                relevant,
                k
            )

            sums[k]["recall"] += recall_at_k(
                recommended,
                relevant,
                k
            )

            sums[k]["ndcg"] += ndcg_at_k(
                recommended,
                relevant,
                k
            )

    if recommendation_file is not None:
        recommendation_file.close()

    results = []

    for k in TOP_KS:
        results.append({
            "scenario": label,
            "k": k,
            "evaluated_users": evaluated_users,
            "precision_at_k": (
                sums[k]["precision"]
                / evaluated_users
                if evaluated_users
                else 0.0
            ),
            "recall_at_k": (
                sums[k]["recall"]
                / evaluated_users
                if evaluated_users
                else 0.0
            ),
            "ndcg_at_k": (
                sums[k]["ndcg"]
                / evaluated_users
                if evaluated_users
                else 0.0
            ),
        })

    print(
        f"Evaluated users: {evaluated_users:,}"
    )

    for row in results:
        print(
            f"  K={row['k']:>2} | "
            f"Precision={row['precision_at_k']:.6f} | "
            f"Recall={row['recall_at_k']:.6f} | "
            f"NDCG={row['ndcg_at_k']:.6f}"
        )

    if save_recommendations:
        print(
            f"Recommendations: "
            f"{recommendation_path}"
        )

    return results


def save_metrics(
    standard_results,
    cold_results,
):
    fields = [
        "scenario",
        "k",
        "evaluated_users",
        "precision_at_k",
        "recall_at_k",
        "ndcg_at_k",
    ]

    standard_path = (
        OUTPUT_DIR /
        "cb_metrics.csv"
    )

    with standard_path.open(
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=fields
        )

        writer.writeheader()
        writer.writerows(standard_results)

    cold_path = (
        OUTPUT_DIR /
        "cb_cold_start_metrics.csv"
    )

    with cold_path.open(
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=fields
        )

        writer.writeheader()
        writer.writerows(cold_results)

    print(f"\nSaved: {standard_path}")
    print(f"Saved: {cold_path}")


def save_readme(feature_columns):
    path = OUTPUT_DIR / "README_cb.txt"

    detected = "\n".join(
        f"- {key}: {value}"
        for key, value in feature_columns.items()
        if value is not None
    )

    text = f"""CONTENT-BASED FILTERING

Input:
06_dataset_final/final_books_corrected.csv
07_train_test_split/train.csv.gz
07_train_test_split/test.csv.gz
07_train_test_split/cold_start_corrected/known_1.csv.gz
07_train_test_split/cold_start_corrected/known_3.csv.gz
07_train_test_split/cold_start_corrected/known_5.csv.gz

Detected metadata fields:
{detected}

Representation:
- TF-IDF
- lowercase
- unicode accent stripping
- English stop-word removal
- unigrams + bigrams
- max 100,000 features
- min_df=2
- max_df=0.95

Field weighting in content document:
- title x4
- genre/categories/tags x3
- author x2
- description/synopsis x1

Similarity:
- Cosine similarity
- 100 nearest content neighbors per book

User profile:
- Full TRAIN profile for standard evaluation.
- K=1, K=3, K=5 known ratings from TRAIN for cold-start.
- Known books are excluded from recommendations.

Evaluation:
- Standard: TEST from 07_train_test_split/test.csv.gz
- Cold-start: SAME TEST for K=1, K=3, K=5
- Precision@5 / Recall@5 / NDCG@5
- Precision@10 / Recall@10 / NDCG@10

Leakage control:
- Test ratings are not used to build TF-IDF or item similarity.
- Cold-start profiles use only TRAIN.
- The evaluation target remains the same TEST set.

Important:
This model is content-based, so it can recommend based on
book metadata even when user history is very limited.
"""

    path.write_text(
        text,
        encoding="utf-8"
    )

    print(f"Saved: {path}")


def main():
    start = time.time()

    print("=" * 70)
    print("10 - CONTENT-BASED FILTERING")
    print("=" * 70)

    books, book_id_col, feature_columns = load_books()

    book_ids, documents = build_content_text(
        books,
        feature_columns
    )

    matrix, vectorizer = build_tfidf(
        book_ids,
        documents
    )

    neighbors = build_neighbors(
        matrix,
        book_ids
    )

    book_to_idx = {
        book_id: idx
        for idx, book_id in enumerate(book_ids)
    }

    idx_to_book = {
        idx: book_id
        for idx, book_id in enumerate(book_ids)
    }

    test_items = load_test_items()

    # Standard: full TRAIN user profile.
    train_profiles, train_total = load_interactions(
        TRAIN_FILE
    )

    print(
        f"\nFull TRAIN profiles: "
        f"{len(train_profiles):,} users / "
        f"{train_total:,} interactions"
    )

    standard_results = evaluate(
        label="standard_train_test",
        profiles=train_profiles,
        test_items=test_items,
        neighbors=neighbors,
        book_to_idx=book_to_idx,
        idx_to_book=idx_to_book,
        save_recommendations=True,
    )

    cold_results = []

    for k in [1, 3, 5]:
        print(
            f"\nMemuat corrected cold-start K={k}..."
        )

        known = load_known(k)

        results = evaluate(
            label=f"cold_start_{k}_known",
            profiles=known,
            test_items=test_items,
            neighbors=neighbors,
            book_to_idx=book_to_idx,
            idx_to_book=idx_to_book,
            save_recommendations=False,
        )

        cold_results.extend(results)

    save_metrics(
        standard_results,
        cold_results
    )

    save_readme(feature_columns)

    elapsed = (
        time.time() - start
    ) / 60

    print("\n" + "=" * 70)
    print("10 - CONTENT-BASED FILTERING SELESAI")
    print("=" * 70)

    print(
        f"Waktu total : "
        f"{elapsed:.2f} menit"
    )

    print(
        f"Output      : "
        f"{OUTPUT_DIR}"
    )

    print("\nFile utama:")
    print("  - content_book_mapping.csv")
    print("  - content_neighbors.csv")
    print("  - cb_recommendations_top10.csv.gz")
    print("  - cb_metrics.csv")
    print("  - cb_cold_start_metrics.csv")
    print("  - feature_summary.csv")
    print("  - README_cb.txt")


if __name__ == "__main__":
    main()
