import csv
import gzip
import math
import time
from collections import defaultdict
from pathlib import Path

# ============================================================
# 13 - FINAL EVALUATION
# ============================================================
#
# Final, locked evaluation on ORIGINAL TEST.
#
# Models:
#   1. Popularity
#   2. Item-Based Collaborative Filtering
#   3. Content-Based Filtering
#   4. Hybrid (alpha selected by validation)
#
# IMPORTANT:
#   Alpha is LOCKED to the value selected in:
#       12_validation/best_alpha.csv
#
#   The original TEST is used ONLY here for final evaluation.
#   No hyperparameter is selected after seeing these results.
#
# Inputs:
#   06_dataset_final/final_interactions_corrected.csv.gz
#   07_train_test_split/train.csv.gz
#   07_train_test_split/test.csv.gz
#   07_train_test_split/cold_start_corrected/known_1.csv.gz
#   07_train_test_split/cold_start_corrected/known_3.csv.gz
#   07_train_test_split/cold_start_corrected/known_5.csv.gz
#
#   09_collaborative_filtering/item_neighbors.csv
#   10_content_based/content_neighbors.csv
#
# Outputs:
#   13_final_evaluation/
#       final_model_metrics.csv
#       final_cold_start_metrics.csv
#       final_model_ranking.csv
#       final_summary.csv
#       README_final_evaluation.txt
#
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

DATASET_DIR = BASE_DIR / "06_dataset_final"
SPLIT_DIR = BASE_DIR / "07_train_test_split"
COLD_DIR = SPLIT_DIR / "cold_start_corrected"

CF_DIR = BASE_DIR / "09_collaborative_filtering"
CB_DIR = BASE_DIR / "10_content_based"
VALIDATION_DIR = BASE_DIR / "12_validation"

OUTPUT_DIR = BASE_DIR / "13_final_evaluation"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TRAIN_FILE = SPLIT_DIR / "train.csv.gz"
TEST_FILE = SPLIT_DIR / "test.csv.gz"

FINAL_INTERACTIONS = (
    DATASET_DIR /
    "final_interactions_corrected.csv.gz"
)

CF_NEIGHBORS = CF_DIR / "item_neighbors.csv"
CB_NEIGHBORS = CB_DIR / "content_neighbors.csv"

BEST_ALPHA_FILE = (
    VALIDATION_DIR /
    "best_alpha.csv"
)

COLD_FILES = {
    1: COLD_DIR / "known_1.csv.gz",
    3: COLD_DIR / "known_3.csv.gz",
    5: COLD_DIR / "known_5.csv.gz",
}

TOP_KS = [5, 10]
TOP_CANDIDATES = 100


# ------------------------------------------------------------
# Generic loading
# ------------------------------------------------------------

def load_profiles(path):
    profiles = defaultdict(dict)

    if not path.exists():
        raise FileNotFoundError(
            f"File tidak ditemukan:\n{path}"
        )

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

            profiles[user_id][book_id] = float(
                row["rating"]
            )

    return profiles


def load_test():
    test = defaultdict(set)

    if not TEST_FILE.exists():
        raise FileNotFoundError(
            f"Test file tidak ditemukan:\n{TEST_FILE}"
        )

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

            if user_id and book_id:
                test[user_id].add(
                    book_id
                )

    return test


def load_graph(path, label):
    graph = defaultdict(list)

    if not path.exists():
        raise FileNotFoundError(
            f"{label} graph tidak ditemukan:\n{path}"
        )

    with path.open(
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as f:
        reader = csv.DictReader(f)

        for row in reader:
            source = str(
                row["book_id"]
            ).strip()

            target = str(
                row["neighbor_book_id"]
            ).strip()

            similarity = float(
                row["similarity"]
            )

            if source and target and similarity > 0:
                graph[source].append(
                    (target, similarity)
                )

    return graph


# ------------------------------------------------------------
# Popularity
# ------------------------------------------------------------

def build_popularity_ranking():
    """
    Build popularity ranking ONLY from full TRAIN.

    Popularity is:
        number of users who rated the book in TRAIN.

    Mean rating is used only as a deterministic tie-breaker.
    """

    print("\n" + "=" * 70)
    print("POPULARITY - FULL TRAIN")
    print("=" * 70)

    counts = defaultdict(int)
    rating_sum = defaultdict(float)

    with gzip.open(
        TRAIN_FILE,
        "rt",
        encoding="utf-8"
    ) as f:
        reader = csv.DictReader(f)

        for row in reader:
            book_id = str(
                row["book_id"]
            ).strip()

            if not book_id:
                continue

            counts[book_id] += 1

            try:
                rating_sum[book_id] += float(
                    row["rating"]
                )
            except Exception:
                pass

    ranking = sorted(
        counts,
        key=lambda book_id: (
            -counts[book_id],
            -(
                rating_sum[book_id] /
                counts[book_id]
            ),
            book_id,
        )
    )

    print(
        f"Popularity items: "
        f"{len(ranking):,}"
    )

    return ranking


def popularity_recommend(
    profile,
    ranking,
    top_n=10
):
    known = set(profile)

    return [
        book_id
        for book_id in ranking
        if book_id not in known
    ][:top_n]


# ------------------------------------------------------------
# CF / Content / Hybrid
# ------------------------------------------------------------

def score_profile(
    profile,
    graph
):
    scores = defaultdict(float)
    known = set(profile)

    for source_book, rating in profile.items():

        # Same weighting convention as previous CF/CB stages.
        rating_weight = max(
            float(rating) - 3.0,
            0.1
        )

        for candidate, similarity in graph.get(
            source_book,
            []
        ):
            if candidate in known:
                continue

            scores[candidate] += (
                similarity *
                rating_weight
            )

    ranked = sorted(
        scores.items(),
        key=lambda x: (
            -x[1],
            x[0],
        )
    )

    return dict(
        ranked[:TOP_CANDIDATES]
    )


def normalize(scores):
    if not scores:
        return {}

    minimum = min(
        scores.values()
    )

    maximum = max(
        scores.values()
    )

    if maximum == minimum:
        return {
            key: 1.0
            for key in scores
        }

    return {
        key: (
            (value - minimum) /
            (maximum - minimum)
        )
        for key, value in scores.items()
    }


def cf_recommend(
    profile,
    cf_graph
):
    scores = score_profile(
        profile,
        cf_graph
    )

    return [
        book_id
        for book_id, _
        in sorted(
            scores.items(),
            key=lambda x: (
                -x[1],
                x[0]
            )
        )[:10]
    ]


def content_recommend(
    profile,
    cb_graph
):
    scores = score_profile(
        profile,
        cb_graph
    )

    return [
        book_id
        for book_id, _
        in sorted(
            scores.items(),
            key=lambda x: (
                -x[1],
                x[0]
            )
        )[:10]
    ]


def hybrid_recommend(
    profile,
    cf_graph,
    cb_graph,
    alpha
):
    cf_scores = normalize(
        score_profile(
            profile,
            cf_graph
        )
    )

    cb_scores = normalize(
        score_profile(
            profile,
            cb_graph
        )
    )

    candidates = (
        set(cf_scores) |
        set(cb_scores)
    )

    known = set(profile)

    candidates -= known

    hybrid_scores = {}

    for book_id in candidates:
        hybrid_scores[book_id] = (
            alpha *
            cf_scores.get(
                book_id,
                0.0
            )
            +
            (1.0 - alpha) *
            cb_scores.get(
                book_id,
                0.0
            )
        )

    ranked = sorted(
        hybrid_scores.items(),
        key=lambda x: (
            -x[1],
            x[0],
        )
    )

    return [
        book_id
        for book_id, _
        in ranked[:10]
    ]


# ------------------------------------------------------------
# Metrics
# ------------------------------------------------------------

def precision_at_k(
    recommended,
    relevant,
    k
):
    return (
        sum(
            book_id in relevant
            for book_id in recommended[:k]
        )
        / k
    )


def recall_at_k(
    recommended,
    relevant,
    k
):
    if not relevant:
        return 0.0

    return (
        sum(
            book_id in relevant
            for book_id in recommended[:k]
        )
        / len(relevant)
    )


def ndcg_at_k(
    recommended,
    relevant,
    k
):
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


def evaluate_model(
    model_name,
    profiles,
    test,
    recommend_function
):
    sums = {
        5: [0.0, 0.0, 0.0],
        10: [0.0, 0.0, 0.0],
    }

    evaluated = 0

    for user_id in sorted(test):

        if user_id not in profiles:
            continue

        relevant = test[user_id]
        profile = profiles[user_id]

        recommendations = (
            recommend_function(
                profile
            )
        )

        if not recommendations:
            continue

        evaluated += 1

        for k in TOP_KS:
            sums[k][0] += precision_at_k(
                recommendations,
                relevant,
                k
            )

            sums[k][1] += recall_at_k(
                recommendations,
                relevant,
                k
            )

            sums[k][2] += ndcg_at_k(
                recommendations,
                relevant,
                k
            )

    rows = []

    for k in TOP_KS:
        rows.append({
            "model": model_name,
            "k": k,
            "evaluated_users": evaluated,
            "precision_at_k": (
                sums[k][0] /
                evaluated
                if evaluated
                else 0.0
            ),
            "recall_at_k": (
                sums[k][1] /
                evaluated
                if evaluated
                else 0.0
            ),
            "ndcg_at_k": (
                sums[k][2] /
                evaluated
                if evaluated
                else 0.0
            ),
        })

    return rows


# ------------------------------------------------------------
# Final evaluation
# ------------------------------------------------------------

def main():

    start = time.time()

    print("=" * 70)
    print("13 - FINAL EVALUATION")
    print("=" * 70)

    # --------------------------------------------------------
    # 1. LOCK ALPHA
    # --------------------------------------------------------

    print("\n1. MEMBACA ALPHA TERPILIH DARI VALIDATION")

    if not BEST_ALPHA_FILE.exists():
        raise FileNotFoundError(
            f"best_alpha.csv tidak ditemukan:\n"
            f"{BEST_ALPHA_FILE}"
        )

    with BEST_ALPHA_FILE.open(
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as f:
        row = next(
            csv.DictReader(f)
        )

    alpha = float(
        row["best_alpha"]
    )

    print(
        f"LOCKED ALPHA : {alpha:.2f}"
    )

    # --------------------------------------------------------
    # 2. LOAD DATA
    # --------------------------------------------------------

    print("\n2. MEMBACA FULL TRAIN & ORIGINAL TEST")

    train_profiles = load_profiles(
        TRAIN_FILE
    )

    test = load_test()

    print(
        f"Train users : "
        f"{len(train_profiles):,}"
    )

    print(
        f"Test users  : "
        f"{len(test):,}"
    )

    # --------------------------------------------------------
    # 3. LOAD MODELS
    # --------------------------------------------------------

    print("\n3. MEMBACA MODEL COMPONENTS")

    popularity = build_popularity_ranking()

    print(
        "Loading CF graph..."
    )

    cf_graph = load_graph(
        CF_NEIGHBORS,
        "CF"
    )

    print(
        "Loading Content graph..."
    )

    cb_graph = load_graph(
        CB_NEIGHBORS,
        "Content"
    )

    print(
        f"CF source items : "
        f"{len(cf_graph):,}"
    )

    print(
        f"CB source items : "
        f"{len(cb_graph):,}"
    )

    # --------------------------------------------------------
    # 4. STANDARD FINAL TEST
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("4. FINAL STANDARD TEST")
    print("=" * 70)

    final_rows = []

    final_rows.extend(
        evaluate_model(
            "Popularity",
            train_profiles,
            test,
            lambda profile:
                popularity_recommend(
                    profile,
                    popularity
                )
        )
    )

    final_rows.extend(
        evaluate_model(
            "Item-CF",
            train_profiles,
            test,
            lambda profile:
                cf_recommend(
                    profile,
                    cf_graph
                )
        )
    )

    final_rows.extend(
        evaluate_model(
            "Content-Based",
            train_profiles,
            test,
            lambda profile:
                content_recommend(
                    profile,
                    cb_graph
                )
        )
    )

    final_rows.extend(
        evaluate_model(
            f"Hybrid_alpha_{alpha:.2f}",
            train_profiles,
            test,
            lambda profile:
                hybrid_recommend(
                    profile,
                    cf_graph,
                    cb_graph,
                    alpha
                )
        )
    )

    for row in final_rows:
        print(
            f"{row['model']:<22} "
            f"K={row['k']:>2} | "
            f"P={row['precision_at_k']:.6f} | "
            f"R={row['recall_at_k']:.6f} | "
            f"NDCG={row['ndcg_at_k']:.6f}"
        )

    # --------------------------------------------------------
    # 5. COLD START FINAL TEST
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("5. FINAL COLD-START TEST")
    print("=" * 70)

    cold_rows = []

    for cold_k, path in COLD_FILES.items():

        print(
            f"\nCold-start K={cold_k}"
        )

        profiles = load_profiles(
            path
        )

        print(
            f"Known-profile users: "
            f"{len(profiles):,}"
        )

        cold_rows.extend(
            [
                {
                    **row,
                    "cold_start_k": cold_k,
                }
                for row in evaluate_model(
                    "Popularity",
                    profiles,
                    test,
                    lambda profile:
                        popularity_recommend(
                            profile,
                            popularity
                        )
                )
            ]
        )

        cold_rows.extend(
            [
                {
                    **row,
                    "cold_start_k": cold_k,
                }
                for row in evaluate_model(
                    "Item-CF",
                    profiles,
                    test,
                    lambda profile:
                        cf_recommend(
                            profile,
                            cf_graph
                        )
                )
            ]
        )

        cold_rows.extend(
            [
                {
                    **row,
                    "cold_start_k": cold_k,
                }
                for row in evaluate_model(
                    "Content-Based",
                    profiles,
                    test,
                    lambda profile:
                        content_recommend(
                            profile,
                            cb_graph
                        )
                )
            ]
        )

        cold_rows.extend(
            [
                {
                    **row,
                    "cold_start_k": cold_k,
                }
                for row in evaluate_model(
                    f"Hybrid_alpha_{alpha:.2f}",
                    profiles,
                    test,
                    lambda profile:
                        hybrid_recommend(
                            profile,
                            cf_graph,
                            cb_graph,
                            alpha
                        )
                )
            ]
        )

    for row in cold_rows:
        print(
            f"K={row['cold_start_k']} | "
            f"{row['model']:<22} "
            f"K@{row['k']} | "
            f"P={row['precision_at_k']:.6f} | "
            f"R={row['recall_at_k']:.6f} | "
            f"NDCG={row['ndcg_at_k']:.6f}"
        )

    # --------------------------------------------------------
    # 6. SAVE STANDARD METRICS
    # --------------------------------------------------------

    standard_path = (
        OUTPUT_DIR /
        "final_model_metrics.csv"
    )

    fields = [
        "model",
        "k",
        "evaluated_users",
        "precision_at_k",
        "recall_at_k",
        "ndcg_at_k",
    ]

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
        writer.writerows(
            final_rows
        )

    cold_path = (
        OUTPUT_DIR /
        "final_cold_start_metrics.csv"
    )

    cold_fields = [
        "cold_start_k",
        "model",
        "k",
        "evaluated_users",
        "precision_at_k",
        "recall_at_k",
        "ndcg_at_k",
    ]

    with cold_path.open(
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=cold_fields
        )

        writer.writeheader()
        writer.writerows(
            cold_rows
        )

    # --------------------------------------------------------
    # 7. FINAL MODEL RANKING
    # --------------------------------------------------------

    ranking_rows = []

    for k in TOP_KS:

        rows = [
            row
            for row in final_rows
            if row["k"] == k
        ]

        # Primary metric: NDCG.
        ranked = sorted(
            rows,
            key=lambda row: (
                -row["ndcg_at_k"],
                -row["precision_at_k"],
                -row["recall_at_k"],
            )
        )

        for rank, row in enumerate(
            ranked,
            start=1
        ):
            ranking_rows.append({
                "k": k,
                "rank": rank,
                "model": row["model"],
                "precision_at_k": row[
                    "precision_at_k"
                ],
                "recall_at_k": row[
                    "recall_at_k"
                ],
                "ndcg_at_k": row[
                    "ndcg_at_k"
                ],
            })

    ranking_path = (
        OUTPUT_DIR /
        "final_model_ranking.csv"
    )

    with ranking_path.open(
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=[
                "k",
                "rank",
                "model",
                "precision_at_k",
                "recall_at_k",
                "ndcg_at_k",
            ]
        )

        writer.writeheader()
        writer.writerows(
            ranking_rows
        )

    # --------------------------------------------------------
    # 8. FINAL SUMMARY
    # --------------------------------------------------------

    best5 = max(
        [
            row
            for row in final_rows
            if row["k"] == 5
        ],
        key=lambda row: row["ndcg_at_k"]
    )

    best10 = max(
        [
            row
            for row in final_rows
            if row["k"] == 10
        ],
        key=lambda row: row["ndcg_at_k"]
    )

    summary_path = (
        OUTPUT_DIR /
        "final_summary.csv"
    )

    summary_rows = [
        ("locked_alpha", alpha),
        ("selection_metric", "NDCG@10"),
        ("best_model_at_5_by_ndcg", best5["model"]),
        ("best_ndcg_at_5", best5["ndcg_at_k"]),
        ("best_model_at_10_by_ndcg", best10["model"]),
        ("best_ndcg_at_10", best10["ndcg_at_k"]),
        ("original_test_users", len(test)),
    ]

    with summary_path.open(
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as f:

        writer = csv.writer(f)

        writer.writerow([
            "item",
            "value"
        ])

        writer.writerows(
            summary_rows
        )

    # --------------------------------------------------------
    # 9. README
    # --------------------------------------------------------

    readme_path = (
        OUTPUT_DIR /
        "README_final_evaluation.txt"
    )

    readme = f"""FINAL EVALUATION

Purpose:
Final locked comparison of recommendation models.

Models:
1. Popularity
2. Item-Based Collaborative Filtering
3. Content-Based Filtering
4. Hybrid

Hybrid alpha:
{alpha:.2f}

Alpha source:
12_validation/best_alpha.csv

Selection metric:
NDCG@10 on validation.

Final test:
07_train_test_split/test.csv.gz

The original TEST is used only for this final evaluation.
Alpha is not changed after seeing TEST results.

Standard evaluation:
Full original TRAIN profile -> original TEST.

Cold-start evaluation:
known_1 / known_3 / known_5 -> same original TEST.

Metrics:
Precision@5
Recall@5
NDCG@5
Precision@10
Recall@10
NDCG@10

Model ranking:
Primary metric = NDCG.

Important:
This stage produces the final test-set results.
Do not tune alpha or other hyperparameters after seeing
these final metrics.

Output files:
- final_model_metrics.csv
- final_cold_start_metrics.csv
- final_model_ranking.csv
- final_summary.csv
- README_final_evaluation.txt
"""

    readme_path.write_text(
        readme,
        encoding="utf-8"
    )

    elapsed = (
        time.time() - start
    ) / 60

    print("\n" + "=" * 70)
    print("13 - FINAL EVALUATION SELESAI")
    print("=" * 70)

    print(
        f"Locked alpha : {alpha:.2f}"
    )

    print(
        f"Total waktu  : "
        f"{elapsed:.2f} menit"
    )

    print(
        f"Output       : "
        f"{OUTPUT_DIR}"
    )

    print("\nFile:")
    print("  - final_model_metrics.csv")
    print("  - final_cold_start_metrics.csv")
    print("  - final_model_ranking.csv")
    print("  - final_summary.csv")
    print("  - README_final_evaluation.txt")


if __name__ == "__main__":
    main()
