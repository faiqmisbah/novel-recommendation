import csv
import gzip
import math
import time
from collections import Counter, defaultdict
from pathlib import Path

# ============================================================
# 08 - BASELINE POPULARITY RECOMMENDER
# ============================================================
#
# Struktur project:
#
# novel-recommender/
# ├── 06_dataset_final/
# ├── 07_train_test_split/
# │   ├── train.csv.gz
# │   ├── test.csv.gz
# │   ├── cold_start_1_known.csv.gz
# │   ├── cold_start_3_known.csv.gz
# │   └── cold_start_5_known.csv.gz
# │
# ├── 08_baseline_popularity/       <- otomatis dibuat
# │
# └── 08_baseline_popularity.py
#
# Tujuan:
# Membuat baseline sederhana berbasis popularitas buku.
#
# Popularity score:
#   1. jumlah explicit ratings pada TRAIN
#   2. average rating sebagai tie-breaker
#
# PENTING:
# - Popularity dihitung HANYA dari train.
# - Test tidak digunakan untuk membangun ranking popularitas.
# - Buku yang sudah pernah dilihat user pada train/known profile
#   tidak direkomendasikan.
#
# Evaluasi:
#   Precision@5
#   Recall@5
#   NDCG@5
#   Precision@10
#   Recall@10
#   NDCG@10
#
# Selain evaluasi standard train/test, script juga mengevaluasi
# baseline pada cold-start K=1, K=3, dan K=5.
#
# Output:
#   08_baseline_popularity/
#   ├── popularity_ranking.csv
#   ├── baseline_recommendations_top10.csv.gz
#   ├── baseline_metrics.csv
#   ├── cold_start_baseline_metrics.csv
#   └── README_baseline.txt
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

SPLIT_DIR = BASE_DIR / "07_train_test_split"
OUTPUT_DIR = BASE_DIR / "08_baseline_popularity"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TRAIN_FILE = SPLIT_DIR / "train.csv.gz"
TEST_FILE = SPLIT_DIR / "test.csv.gz"

COLD_START_FILES = {
    1: SPLIT_DIR / "cold_start_1_known.csv.gz",
    3: SPLIT_DIR / "cold_start_3_known.csv.gz",
    5: SPLIT_DIR / "cold_start_5_known.csv.gz",
}

TOP_KS = [5, 10]


def clean_book_id(value):
    return str(value).strip()


def load_train_statistics():
    print("\n" + "=" * 70)
    print("1. MEMBANGUN POPULARITY DARI TRAIN")
    print("=" * 70)

    if not TRAIN_FILE.exists():
        raise FileNotFoundError(
            f"Train file tidak ditemukan:\n{TRAIN_FILE}"
        )

    book_count = Counter()
    book_rating_sum = Counter()
    train_user_items = defaultdict(set)

    total_rows = 0
    total_users = set()

    with gzip.open(
        TRAIN_FILE,
        "rt",
        encoding="utf-8"
    ) as f:

        reader = csv.DictReader(f)

        for row in reader:
            user_id = str(row["user_id"]).strip()
            book_id = clean_book_id(row["book_id"])
            rating = float(row["rating"])

            if not user_id or not book_id:
                continue

            book_count[book_id] += 1
            book_rating_sum[book_id] += rating
            train_user_items[user_id].add(book_id)

            total_rows += 1
            total_users.add(user_id)

    print(f"Train interactions : {total_rows:,}")
    print(f"Train users        : {len(total_users):,}")
    print(f"Books              : {len(book_count):,}")

    return book_count, book_rating_sum, train_user_items


def build_popularity_ranking(book_count, book_rating_sum):
    print("\n" + "=" * 70)
    print("2. MEMBUAT POPULARITY RANKING")
    print("=" * 70)

    ranking = []

    for book_id, count in book_count.items():
        avg_rating = book_rating_sum[book_id] / count

        ranking.append({
            "book_id": book_id,
            "rating_count": count,
            "average_rating": avg_rating,
        })

    # Popularity utama = jumlah rating.
    # Average rating hanya sebagai tie-breaker.
    ranking.sort(
        key=lambda x: (
            -x["rating_count"],
            -x["average_rating"],
            x["book_id"],
        )
    )

    output = OUTPUT_DIR / "popularity_ranking.csv"

    with output.open(
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=[
                "rank",
                "book_id",
                "rating_count",
                "average_rating",
            ]
        )

        writer.writeheader()

        for rank, row in enumerate(ranking, 1):
            writer.writerow({
                "rank": rank,
                "book_id": row["book_id"],
                "rating_count": row["rating_count"],
                "average_rating": round(
                    row["average_rating"],
                    4
                ),
            })

    print(f"Ranking books : {len(ranking):,}")
    print(f"Output        : {output}")

    return ranking


def load_test_items():
    print("\n" + "=" * 70)
    print("3. MEMBACA TEST SET")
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
            user_id = str(row["user_id"]).strip()
            book_id = clean_book_id(row["book_id"])

            if not user_id or not book_id:
                continue

            test_items[user_id].add(book_id)
            total_rows += 1

    print(f"Test rows        : {total_rows:,}")
    print(f"Users with test  : {len(test_items):,}")

    return test_items


def dcg_at_k(recommended, relevant, k):
    score = 0.0

    for index, book_id in enumerate(
        recommended[:k],
        start=1
    ):
        if book_id in relevant:
            score += 1.0 / math.log2(index + 1)

    return score


def ndcg_at_k(recommended, relevant, k):
    if not relevant:
        return 0.0

    actual_dcg = dcg_at_k(
        recommended,
        relevant,
        k
    )

    ideal_hits = min(
        len(relevant),
        k
    )

    ideal_dcg = sum(
        1.0 / math.log2(i + 1)
        for i in range(1, ideal_hits + 1)
    )

    return (
        actual_dcg / ideal_dcg
        if ideal_dcg
        else 0.0
    )


def evaluate(
    ranking,
    user_known_items,
    user_test_items,
    label="standard",
    save_recommendations=False
):
    print("\n" + "=" * 70)
    print(f"EVALUASI: {label}")
    print("=" * 70)

    metric_sums = {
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
        "baseline_recommendations_top10.csv.gz"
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
                "rating_count",
                "average_rating",
            ]
        )

        recommendation_writer.writeheader()

    # Ranking berupa list dict.
    # Candidate book dipilih dengan melewati buku yang sudah known.
    for user_id in sorted(user_test_items):
        relevant = user_test_items[user_id]

        if not relevant:
            continue

        known = user_known_items.get(
            user_id,
            set()
        )

        recommendations = []

        for book in ranking:
            book_id = book["book_id"]

            if book_id in known:
                continue

            recommendations.append(book)

            if len(recommendations) >= 10:
                break

        recommended_ids = [
            x["book_id"]
            for x in recommendations
        ]

        if save_recommendations:
            for rank, book in enumerate(
                recommendations,
                start=1
            ):
                recommendation_writer.writerow({
                    "user_id": user_id,
                    "rank": rank,
                    "book_id": book["book_id"],
                    "rating_count": book["rating_count"],
                    "average_rating": round(
                        book["average_rating"],
                        4
                    ),
                })

        evaluated_users += 1

        for k in TOP_KS:
            top_k = recommended_ids[:k]

            hits = sum(
                1
                for book_id in top_k
                if book_id in relevant
            )

            precision = (
                hits / k
                if k
                else 0.0
            )

            recall = (
                hits / len(relevant)
                if relevant
                else 0.0
            )

            ndcg = ndcg_at_k(
                top_k,
                relevant,
                k
            )

            metric_sums[k]["precision"] += precision
            metric_sums[k]["recall"] += recall
            metric_sums[k]["ndcg"] += ndcg

    if recommendation_file is not None:
        recommendation_file.close()

    rows = []

    for k in TOP_KS:
        rows.append({
            "scenario": label,
            "k": k,
            "evaluated_users": evaluated_users,
            "precision_at_k": (
                metric_sums[k]["precision"]
                / evaluated_users
                if evaluated_users
                else 0.0
            ),
            "recall_at_k": (
                metric_sums[k]["recall"]
                / evaluated_users
                if evaluated_users
                else 0.0
            ),
            "ndcg_at_k": (
                metric_sums[k]["ndcg"]
                / evaluated_users
                if evaluated_users
                else 0.0
            ),
        })

    print(f"Evaluated users: {evaluated_users:,}")

    for row in rows:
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

    return rows


def run_cold_start(
    ranking,
    cold_start_level
):
    input_path = COLD_START_FILES[
        cold_start_level
    ]

    if not input_path.exists():
        raise FileNotFoundError(
            f"Cold-start file tidak ditemukan:\n{input_path}"
        )

    print("\n" + "=" * 70)
    print(
        f"COLD-START K={cold_start_level}"
    )
    print("=" * 70)

    known_items = defaultdict(set)
    test_items = defaultdict(set)

    with gzip.open(
        input_path,
        "rt",
        encoding="utf-8"
    ) as f:

        reader = csv.DictReader(f)

        for row in reader:
            user_id = str(row["user_id"]).strip()
            book_id = clean_book_id(row["book_id"])

            if row["split"] == "known":
                known_items[user_id].add(book_id)

            elif row["split"] == "test":
                test_items[user_id].add(book_id)

    return evaluate(
        ranking=ranking,
        user_known_items=known_items,
        user_test_items=test_items,
        label=f"cold_start_{cold_start_level}_known",
        save_recommendations=False
    )


def save_metrics(
    standard_rows,
    cold_rows
):
    path = OUTPUT_DIR / "baseline_metrics.csv"

    rows = standard_rows

    with path.open(
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=[
                "scenario",
                "k",
                "evaluated_users",
                "precision_at_k",
                "recall_at_k",
                "ndcg_at_k",
            ]
        )

        writer.writeheader()
        writer.writerows(rows)

    cold_path = (
        OUTPUT_DIR /
        "cold_start_baseline_metrics.csv"
    )

    with cold_path.open(
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=[
                "scenario",
                "k",
                "evaluated_users",
                "precision_at_k",
                "recall_at_k",
                "ndcg_at_k",
            ]
        )

        writer.writeheader()
        writer.writerows(cold_rows)

    print(f"\nSaved: {path}")
    print(f"Saved: {cold_path}")


def save_readme():
    path = OUTPUT_DIR / "README_baseline.txt"

    text = """BASELINE POPULARITY RECOMMENDER

Input:
07_train_test_split/train.csv.gz
07_train_test_split/test.csv.gz

Popularity:
- Ranking berdasarkan jumlah explicit ratings pada TRAIN.
- Average rating digunakan sebagai tie-breaker.
- Test tidak digunakan untuk menghitung popularity.

Recommendation:
- Buku yang sudah muncul pada known user profile tidak
  direkomendasikan.
- Top-10 candidate digunakan sebagai recommendation list.

Standard evaluation:
- train.csv.gz -> popularity model
- test.csv.gz -> evaluation
- Precision@5
- Recall@5
- NDCG@5
- Precision@10
- Recall@10
- NDCG@10

Cold-start:
- K=1 known rating
- K=3 known ratings
- K=5 known ratings

Untuk cold-start, popularity tetap dibangun dari MAIN TRAIN.
Known ratings hanya digunakan untuk menghapus buku yang sudah
diketahui user dari candidate recommendation.

Catatan:
Baseline ini adalah pembanding sederhana. Model berikutnya
harus dibandingkan terhadap baseline ini dengan split evaluasi
yang sama.
"""

    path.write_text(
        text,
        encoding="utf-8"
    )

    print(f"Saved: {path}")


def main():
    start = time.time()

    print("=" * 70)
    print("08 - BASELINE POPULARITY RECOMMENDER")
    print("=" * 70)

    book_count, book_rating_sum, train_user_items = (
        load_train_statistics()
    )

    ranking = build_popularity_ranking(
        book_count,
        book_rating_sum
    )

    test_items = load_test_items()

    # Standard evaluation.
    standard_rows = evaluate(
        ranking=ranking,
        user_known_items=train_user_items,
        user_test_items=test_items,
        label="standard_train_test",
        save_recommendations=True
    )

    # Cold-start evaluations.
    cold_rows = []

    for k in [1, 3, 5]:
        rows = run_cold_start(
            ranking,
            k
        )
        cold_rows.extend(rows)

    save_metrics(
        standard_rows,
        cold_rows
    )

    save_readme()

    elapsed = (time.time() - start) / 60

    print("\n" + "=" * 70)
    print("08 - BASELINE SELESAI")
    print("=" * 70)
    print(f"Waktu total : {elapsed:.2f} menit")
    print(f"Output      : {OUTPUT_DIR}")

    print("\nFile utama:")
    print("  - popularity_ranking.csv")
    print("  - baseline_recommendations_top10.csv.gz")
    print("  - baseline_metrics.csv")
    print("  - cold_start_baseline_metrics.csv")
    print("  - README_baseline.txt")

    print("\nTahap berikutnya:")
    print("  09 - Collaborative Filtering")


if __name__ == "__main__":
    main()
