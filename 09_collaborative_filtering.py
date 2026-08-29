import csv
import gzip
import math
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.neighbors import NearestNeighbors

# ============================================================
# 09 - ITEM-BASED COLLABORATIVE FILTERING
# ============================================================
#
# Input:
#   07_train_test_split/
#       train.csv.gz
#       test.csv.gz
#       cold_start_corrected/
#           known_1.csv.gz
#           known_3.csv.gz
#           known_5.csv.gz
#
# Output:
#   09_collaborative_filtering/
#       item_mapping.csv
#       item_neighbors.csv
#       cf_recommendations_top10.csv.gz
#       cf_metrics.csv
#       cf_cold_start_metrics.csv
#       README_cf.txt
#
# Model:
#   Item-Based Collaborative Filtering
#   Similarity: Cosine similarity
#   Neighbors per item: 100
#
# Training:
#   Hanya TRAIN 80% yang digunakan untuk membentuk item-item
#   similarity.
#
# Standard evaluation:
#   Full TRAIN user profile -> TEST
#
# Cold-start:
#   Full TRAIN tetap menjadi sumber item-item similarity.
#   Namun user profile dibatasi menjadi:
#       K=1, K=3, K=5
#   dari cold_start_corrected/known_K.csv.gz.
#   Semua skenario dievaluasi pada TEST yang sama.
#
# Recommendation:
#   Untuk setiap item yang pernah diberi rating oleh user,
#   ambil item-item neighbor terdekat dan akumulasikan:
#
#       score(candidate) =
#           sum(similarity * user_rating)
#
#   Buku yang sudah ada pada known user profile dikeluarkan.
#
# Metrics:
#   Precision@5, Recall@5, NDCG@5
#   Precision@10, Recall@10, NDCG@10
#
# Catatan:
#   NearestNeighbors digunakan agar kita tidak membuat matriks
#   similarity dense 62k x 62k yang akan sangat besar.
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

SPLIT_DIR = BASE_DIR / "07_train_test_split"
COLD_DIR = SPLIT_DIR / "cold_start_corrected"

OUTPUT_DIR = BASE_DIR / "09_collaborative_filtering"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TRAIN_FILE = SPLIT_DIR / "train.csv.gz"
TEST_FILE = SPLIT_DIR / "test.csv.gz"

COLD_FILES = {
    1: COLD_DIR / "known_1.csv.gz",
    3: COLD_DIR / "known_3.csv.gz",
    5: COLD_DIR / "known_5.csv.gz",
}

N_NEIGHBORS = 100
TOP_KS = [5, 10]


def load_train():
    print("\n" + "=" * 70)
    print("1. MEMBACA TRAIN SET")
    print("=" * 70)

    if not TRAIN_FILE.exists():
        raise FileNotFoundError(
            f"Train file tidak ditemukan:\n{TRAIN_FILE}"
        )

    interactions = []
    user_items = defaultdict(dict)
    item_users = defaultdict(dict)
    users = set()
    books = set()

    with gzip.open(
        TRAIN_FILE,
        "rt",
        encoding="utf-8"
    ) as f:
        reader = csv.DictReader(f)

        for row in reader:
            user_id = str(row["user_id"]).strip()
            book_id = str(row["book_id"]).strip()
            rating = float(row["rating"])

            if not user_id or not book_id:
                continue

            interactions.append((user_id, book_id, rating))
            user_items[user_id][book_id] = rating
            item_users[book_id][user_id] = rating

            users.add(user_id)
            books.add(book_id)

    print(f"Train interactions : {len(interactions):,}")
    print(f"Train users        : {len(users):,}")
    print(f"Train books        : {len(books):,}")

    return interactions, user_items, item_users, users, books


def build_sparse_matrix(interactions):
    print("\n" + "=" * 70)
    print("2. MEMBANGUN USER-ITEM SPARSE MATRIX")
    print("=" * 70)

    user_ids = sorted({
        x[0]
        for x in interactions
    })

    book_ids = sorted({
        x[1]
        for x in interactions
    })

    user_to_idx = {
        user_id: idx
        for idx, user_id in enumerate(user_ids)
    }

    book_to_idx = {
        book_id: idx
        for idx, book_id in enumerate(book_ids)
    }

    rows = np.empty(
        len(interactions),
        dtype=np.int32
    )
    cols = np.empty(
        len(interactions),
        dtype=np.int32
    )
    data = np.empty(
        len(interactions),
        dtype=np.float32
    )

    for i, (user_id, book_id, rating) in enumerate(
        interactions
    ):
        rows[i] = user_to_idx[user_id]
        cols[i] = book_to_idx[book_id]
        data[i] = rating

    matrix = csr_matrix(
        (data, (rows, cols)),
        shape=(
            len(user_ids),
            len(book_ids)
        ),
        dtype=np.float32
    )

    print(
        f"Matrix shape       : "
        f"{matrix.shape[0]:,} users x "
        f"{matrix.shape[1]:,} books"
    )
    print(f"Non-zero ratings   : {matrix.nnz:,}")

    return (
        matrix,
        user_ids,
        book_ids,
        user_to_idx,
        book_to_idx,
    )


def build_item_neighbors(matrix, book_ids):
    print("\n" + "=" * 70)
    print("3. MEMBANGUN ITEM-ITEM COSINE SIMILARITY")
    print("=" * 70)

    print(
        f"Neighbors per item : {N_NEIGHBORS}"
    )

    # Item x user matrix.
    item_user = matrix.T.tocsr()

    n_items = item_user.shape[0]

    # Include self-neighbor, then remove it.
    n_query_neighbors = min(
        N_NEIGHBORS + 1,
        n_items
    )

    model = NearestNeighbors(
        n_neighbors=n_query_neighbors,
        metric="cosine",
        algorithm="brute",
        n_jobs=-1,
    )

    start = time.time()

    model.fit(item_user)

    distances, indices = model.kneighbors(
        item_user,
        return_distance=True
    )

    elapsed = time.time() - start

    neighbors = {}

    for item_idx in range(n_items):
        item_neighbors = []

        for distance, neighbor_idx in zip(
            distances[item_idx],
            indices[item_idx]
        ):
            if neighbor_idx == item_idx:
                continue

            similarity = 1.0 - float(distance)

            if similarity <= 0:
                continue

            item_neighbors.append(
                (
                    neighbor_idx,
                    similarity
                )
            )

            if len(item_neighbors) >= N_NEIGHBORS:
                break

        neighbors[item_idx] = item_neighbors

    print(
        f"Similarity selesai dalam "
        f"{elapsed / 60:.2f} menit"
    )

    avg_neighbors = (
        np.mean([
            len(v)
            for v in neighbors.values()
        ])
        if neighbors
        else 0
    )

    print(
        f"Average positive neighbors: "
        f"{avg_neighbors:.2f}"
    )

    # Save item mapping.
    mapping_path = (
        OUTPUT_DIR /
        "item_mapping.csv"
    )

    with mapping_path.open(
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=[
                "item_index",
                "book_id",
            ]
        )

        writer.writeheader()

        for idx, book_id in enumerate(book_ids):
            writer.writerow({
                "item_index": idx,
                "book_id": book_id,
            })

    # Save sparse neighbor graph.
    neighbor_path = (
        OUTPUT_DIR /
        "item_neighbors.csv"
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
            book_id = book_ids[item_idx]

            for neighbor_idx, similarity in item_neighbors:
                writer.writerow({
                    "book_id": book_id,
                    "neighbor_book_id": (
                        book_ids[neighbor_idx]
                    ),
                    "similarity": round(
                        similarity,
                        6
                    ),
                })

    print(f"Item mapping  : {mapping_path}")
    print(f"Neighbor graph: {neighbor_path}")

    return neighbors


def load_test():
    print("\n" + "=" * 70)
    print("4. MEMBACA TEST SET")
    print("=" * 70)

    if not TEST_FILE.exists():
        raise FileNotFoundError(
            f"Test file tidak ditemukan:\n{TEST_FILE}"
        )

    test_items = defaultdict(set)
    total_rows = 0

    with gzip.open(
        TEST_FILE,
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

            test_items[user_id].add(book_id)
            total_rows += 1

    print(f"Test interactions : {total_rows:,}")
    print(f"Test users        : {len(test_items):,}")

    return test_items


def load_cold_known(k):
    path = COLD_FILES[k]

    if not path.exists():
        raise FileNotFoundError(
            f"Cold-start file tidak ditemukan:\n{path}"
        )

    known = defaultdict(dict)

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
            rating = float(row["rating"])

            known[user_id][book_id] = rating

    return known


def precision_at_k(recommended, relevant, k):
    top = recommended[:k]

    if not top:
        return 0.0

    hits = sum(
        1
        for book_id in top
        if book_id in relevant
    )

    return hits / k


def recall_at_k(recommended, relevant, k):
    if not relevant:
        return 0.0

    top = recommended[:k]

    hits = sum(
        1
        for book_id in top
        if book_id in relevant
    )

    return hits / len(relevant)


def ndcg_at_k(recommended, relevant, k):
    if not relevant:
        return 0.0

    top = recommended[:k]

    dcg = 0.0

    for rank, book_id in enumerate(
        top,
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
        1.0 / math.log2(rank + 1)
        for rank in range(
            1,
            ideal_hits + 1
        )
    )

    return dcg / idcg if idcg else 0.0


def recommend_for_user(
    known_profile,
    neighbors,
    book_to_idx,
    idx_to_book,
    top_n=10,
):
    """
    Weighted item-item CF.

    Score candidate:
        sum(similarity * rating)

    Candidate yang sudah dikenal user dikeluarkan.
    """

    known_books = set(
        known_profile.keys()
    )

    scores = defaultdict(float)

    for book_id, rating in known_profile.items():
        item_idx = book_to_idx.get(book_id)

        if item_idx is None:
            continue

        for neighbor_idx, similarity in neighbors.get(
            item_idx,
            []
        ):
            candidate_id = idx_to_book[
                neighbor_idx
            ]

            if candidate_id in known_books:
                continue

            scores[candidate_id] += (
                similarity * rating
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


def evaluate(
    label,
    user_profiles,
    test_items,
    neighbors,
    book_to_idx,
    idx_to_book,
    save_recommendations=False,
):
    print("\n" + "=" * 70)
    print(f"EVALUASI CF: {label}")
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
        "cf_recommendations_top10.csv.gz"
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
                "score",
            ]
        )

        recommendation_writer.writeheader()

    for user_id in sorted(test_items):
        relevant = test_items[user_id]

        if user_id not in user_profiles:
            continue

        profile = user_profiles[user_id]

        recommended = recommend_for_user(
            known_profile=profile,
            neighbors=neighbors,
            book_to_idx=book_to_idx,
            idx_to_book=idx_to_book,
            top_n=10,
        )

        if save_recommendations:
            for rank, book_id in enumerate(
                recommended,
                start=1
            ):
                # Recalculate score for output.
                score = 0.0

                for known_book, rating in profile.items():
                    known_idx = book_to_idx.get(
                        known_book
                    )

                    if known_idx is None:
                        continue

                    for neighbor_idx, similarity in neighbors.get(
                        known_idx,
                        []
                    ):
                        if (
                            idx_to_book[neighbor_idx]
                            == book_id
                        ):
                            score += (
                                similarity * rating
                            )

                recommendation_writer.writerow({
                    "user_id": user_id,
                    "rank": rank,
                    "book_id": book_id,
                    "score": round(score, 6),
                })

        evaluated_users += 1

        for k in TOP_KS:
            sums[k]["precision"] += (
                precision_at_k(
                    recommended,
                    relevant,
                    k
                )
            )

            sums[k]["recall"] += (
                recall_at_k(
                    recommended,
                    relevant,
                    k
                )
            )

            sums[k]["ndcg"] += (
                ndcg_at_k(
                    recommended,
                    relevant,
                    k
                )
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
        f"Evaluated users: "
        f"{evaluated_users:,}"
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
    cold_results
):
    fields = [
        "scenario",
        "k",
        "evaluated_users",
        "precision_at_k",
        "recall_at_k",
        "ndcg_at_k",
    ]

    path = OUTPUT_DIR / "cf_metrics.csv"

    with path.open(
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
        "cf_cold_start_metrics.csv"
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

    print(f"\nSaved: {path}")
    print(f"Saved: {cold_path}")


def save_readme():
    path = OUTPUT_DIR / "README_cf.txt"

    text = """ITEM-BASED COLLABORATIVE FILTERING

Input:
07_train_test_split/train.csv.gz
07_train_test_split/test.csv.gz
07_train_test_split/cold_start_corrected/known_1.csv.gz
07_train_test_split/cold_start_corrected/known_3.csv.gz
07_train_test_split/cold_start_corrected/known_5.csv.gz

Model:
- Item-Based Collaborative Filtering
- Cosine similarity
- 100 nearest neighbors per item
- Similarity graph dibangun HANYA dari TRAIN.

Scoring:
score(candidate) =
    sum(cosine_similarity(known_item, candidate)
        * user_rating)

Buku yang sudah diketahui user tidak direkomendasikan.

Standard evaluation:
- Full TRAIN profile -> TEST
- Precision@5
- Recall@5
- NDCG@5
- Precision@10
- Recall@10
- NDCG@10

Corrected cold-start:
- K=1: user profile hanya 1 rating dari TRAIN
- K=3: user profile hanya 3 rating dari TRAIN
- K=5: user profile hanya 5 rating dari TRAIN
- Semua skenario menggunakan TEST yang sama.

Catatan metodologis:
Item-item similarity tetap dibangun dari seluruh TRAIN.
Pembatasan K hanya diterapkan pada informasi profil user.
Ini memungkinkan kita mengukur dampak keterbatasan histori
pengguna secara langsung tanpa mengganti target evaluasi.

Jangan gunakan cold-start files lama dari tahap 07 sebagai
hasil evaluasi final.
"""


    path.write_text(
        text,
        encoding="utf-8"
    )

    print(f"Saved: {path}")


def main():
    start = time.time()

    print("=" * 70)
    print("09 - ITEM-BASED COLLABORATIVE FILTERING")
    print("=" * 70)

    (
        interactions,
        train_user_items,
        item_users,
        users,
        books,
    ) = load_train()

    (
        matrix,
        user_ids,
        book_ids,
        user_to_idx,
        book_to_idx,
    ) = build_sparse_matrix(
        interactions
    )

    idx_to_book = {
        idx: book_id
        for idx, book_id in enumerate(
            book_ids
        )
    }

    neighbors = build_item_neighbors(
        matrix,
        book_ids
    )

    test_items = load_test()

    # --------------------------------------------------------
    # Standard
    # --------------------------------------------------------
    standard_results = evaluate(
        label="standard_train_test",
        user_profiles=train_user_items,
        test_items=test_items,
        neighbors=neighbors,
        book_to_idx=book_to_idx,
        idx_to_book=idx_to_book,
        save_recommendations=True,
    )

    # --------------------------------------------------------
    # Corrected cold-start
    # --------------------------------------------------------
    cold_results = []

    for k in [1, 3, 5]:
        print(
            f"\nMemuat corrected cold-start K={k}..."
        )

        known_profile = load_cold_known(k)

        results = evaluate(
            label=f"cold_start_{k}_known",
            user_profiles=known_profile,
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

    save_readme()

    elapsed = (
        time.time() - start
    ) / 60

    print("\n" + "=" * 70)
    print("09 - COLLABORATIVE FILTERING SELESAI")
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
    print("  - item_mapping.csv")
    print("  - item_neighbors.csv")
    print("  - cf_recommendations_top10.csv.gz")
    print("  - cf_metrics.csv")
    print("  - cf_cold_start_metrics.csv")
    print("  - README_cf.txt")


if __name__ == "__main__":
    main()
