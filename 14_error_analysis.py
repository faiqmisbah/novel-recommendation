import csv
import gzip
import math
import time
from collections import Counter, defaultdict
from pathlib import Path

# ============================================================
# 14 - ERROR ANALYSIS, COVERAGE & DIVERSITY
# ============================================================
#
# Tujuan:
# Menganalisis kualitas rekomendasi final tanpa mengubah model.
#
# Model yang dibandingkan:
#   Popularity
#   Item-CF
#   Content-Based
#   Hybrid alpha terpilih
#
# Fokus:
#   1. Coverage
#   2. Recommendation concentration / popularity bias
#   3. Hit distribution
#   4. Diversity / intra-list diversity
#   5. Novelty sederhana berbasis popularitas
#   6. Per-user error summary
#
# IMPORTANT:
# Tahap ini ANALISIS, bukan tuning.
# TEST tetap digunakan sebagai evaluation target sesuai tahap 13.
# Tidak ada parameter model yang diubah.
#
# ============================================================

BASE = Path(__file__).resolve().parent

DATASET = BASE / "06_dataset_final"
SPLIT = BASE / "07_train_test_split"
CF_DIR = BASE / "09_collaborative_filtering"
CB_DIR = BASE / "10_content_based"
VALIDATION = BASE / "12_validation"
FINAL_DIR = BASE / "13_final_evaluation"
OUT = BASE / "14_error_analysis"
OUT.mkdir(parents=True, exist_ok=True)

TRAIN = SPLIT / "train.csv.gz"
TEST = SPLIT / "test.csv.gz"
BOOKS = DATASET / "final_books_corrected.csv"

CF_GRAPH = CF_DIR / "item_neighbors.csv"
CB_GRAPH = CB_DIR / "content_neighbors.csv"
BEST_ALPHA = VALIDATION / "best_alpha.csv"

TOP_K = 10
TOP_CANDIDATES = 100


def read_profiles(path):
    profiles = defaultdict(dict)

    with gzip.open(path, "rt", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            u = r["user_id"].strip()
            b = r["book_id"].strip()
            if u and b:
                profiles[u][b] = float(r["rating"])

    return profiles


def read_test(path):
    targets = defaultdict(set)

    with gzip.open(path, "rt", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            u = r["user_id"].strip()
            b = r["book_id"].strip()
            if u and b:
                targets[u].add(b)

    return targets


def read_graph(path):
    graph = defaultdict(list)

    with path.open("r", encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            a = r["book_id"].strip()
            b = r["neighbor_book_id"].strip()
            s = float(r["similarity"])

            if a and b and s > 0:
                graph[a].append((b, s))

    return graph


def read_books(path):
    if not path.exists():
        return {}

    books = {}

    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)

        for r in reader:
            book_id = (
                r.get("book_id")
                or r.get("id")
                or ""
            ).strip()

            if book_id:
                books[book_id] = r

    return books


def get_alpha():
    with BEST_ALPHA.open(
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as f:
        row = next(csv.DictReader(f))

    return float(row["best_alpha"])


def build_popularity(train):
    counts = Counter()

    for profile in train.values():
        for book_id in profile:
            counts[book_id] += 1

    ranking = [
        b for b, _
        in counts.most_common()
    ]

    return counts, ranking


def score_profile(profile, graph):
    scores = defaultdict(float)
    known = set(profile)

    for source, rating in profile.items():
        weight = max(
            rating - 3.0,
            0.1
        )

        for candidate, sim in graph.get(
            source,
            []
        ):
            if candidate not in known:
                scores[candidate] += sim * weight

    ranked = sorted(
        scores.items(),
        key=lambda x: (-x[1], x[0])
    )

    return dict(
        ranked[:TOP_CANDIDATES]
    )


def normalize(scores):
    if not scores:
        return {}

    lo = min(scores.values())
    hi = max(scores.values())

    if lo == hi:
        return {
            k: 1.0
            for k in scores
        }

    return {
        k: (v - lo) / (hi - lo)
        for k, v in scores.items()
    }


def recommend_cf(profile, graph):
    scores = score_profile(
        profile,
        graph
    )

    return [
        b for b, _
        in sorted(
            scores.items(),
            key=lambda x: (-x[1], x[0])
        )[:TOP_K]
    ]


def recommend_cb(profile, graph):
    scores = score_profile(
        profile,
        graph
    )

    return [
        b for b, _
        in sorted(
            scores.items(),
            key=lambda x: (-x[1], x[0])
        )[:TOP_K]
    ]


def recommend_hybrid(
    profile,
    cf,
    cb,
    alpha
):
    cf_scores = normalize(
        score_profile(profile, cf)
    )

    cb_scores = normalize(
        score_profile(profile, cb)
    )

    candidates = (
        set(cf_scores) |
        set(cb_scores)
    )

    known = set(profile)
    candidates -= known

    scores = {}

    for b in candidates:
        scores[b] = (
            alpha * cf_scores.get(b, 0.0)
            +
            (1 - alpha) * cb_scores.get(b, 0.0)
        )

    return [
        b for b, _
        in sorted(
            scores.items(),
            key=lambda x: (-x[1], x[0])
        )[:TOP_K]
    ]


def recommend_popularity(
    profile,
    ranking
):
    known = set(profile)

    return [
        b for b in ranking
        if b not in known
    ][:TOP_K]


def jaccard_distance(a, b):
    a = set(a)
    b = set(b)

    if not a and not b:
        return 0.0

    union = a | b

    if not union:
        return 0.0

    return 1 - len(a & b) / len(union)


def intra_list_diversity(
    recommendations,
    graph
):
    """
    Diversity proxy:
    average cosine distance between recommendation items.

    Since the available graph stores positive similarity between
    neighboring items, we use:
        distance = 1 - similarity
    for known neighbor pairs.

    Unknown pairs receive distance=1.
    """

    if len(recommendations) < 2:
        return 0.0

    sims = {}

    for source in recommendations:
        for target, sim in graph.get(
            source,
            []
        ):
            sims[
                (source, target)
            ] = sim

    distances = []

    for i in range(
        len(recommendations)
    ):
        for j in range(
            i + 1,
            len(recommendations)
        ):
            a = recommendations[i]
            b = recommendations[j]

            sim = (
                sims.get((a, b))
                or sims.get((b, a))
                or 0.0
            )

            distances.append(
                1.0 - sim
            )

    return (
        sum(distances) / len(distances)
        if distances
        else 0.0
    )


def novelty(
    recommendations,
    popularity,
    total_users
):
    """
    Novelty = average -log2(popularity probability).

    More novel = higher value.
    Unseen item receives max novelty.
    """

    if not recommendations:
        return 0.0

    values = []

    for book_id in recommendations:
        count = popularity.get(
            book_id,
            0
        )

        if count <= 0:
            values.append(
                math.log2(
                    max(total_users, 2)
                )
            )
        else:
            p = count / total_users
            values.append(
                -math.log2(p)
            )

    return sum(values) / len(values)


def main():
    start = time.time()

    print("=" * 70)
    print("14 - ERROR ANALYSIS, COVERAGE & DIVERSITY")
    print("=" * 70)

    print("\n1. Membaca data...")
    train = read_profiles(TRAIN)
    test = read_test(TEST)

    cf = read_graph(CF_GRAPH)
    cb = read_graph(CB_GRAPH)

    books = read_books(BOOKS)
    alpha = get_alpha()

    popularity_counts, popularity_ranking = build_popularity(
        train
    )

    print(
        f"Train users : {len(train):,}"
    )
    print(
        f"Test users  : {len(test):,}"
    )
    print(
        f"Books       : {len(books):,}"
    )
    print(
        f"Locked alpha: {alpha:.2f}"
    )

    model_functions = {
        "Popularity": lambda p:
            recommend_popularity(
                p,
                popularity_ranking
            ),
        "Item-CF": lambda p:
            recommend_cf(
                p,
                cf
            ),
        "Content-Based": lambda p:
            recommend_cb(
                p,
                cb
            ),
        f"Hybrid_alpha_{alpha:.2f}": lambda p:
            recommend_hybrid(
                p,
                cf,
                cb,
                alpha
            ),
    }

    # --------------------------------------------------------
    # 2. Generate recommendations and analyze
    # --------------------------------------------------------

    print("\n2. Menganalisis rekomendasi...")

    summary = []
    per_user_rows = []
    concentration_rows = []

    for model_name, fn in model_functions.items():

        print(
            f"  {model_name}"
        )

        unique_recommended = set()
        total_recommendations = 0
        total_hits = 0
        users_with_hit = 0
        diversity_sum = 0.0
        novelty_sum = 0.0
        popularity_sum = 0.0

        top_recommended = Counter()

        for user_id in sorted(test):

            if user_id not in train:
                continue

            profile = train[user_id]
            relevant = test[user_id]

            rec = fn(profile)

            if not rec:
                continue

            hits = sum(
                x in relevant
                for x in rec
            )

            if hits > 0:
                users_with_hit += 1

            total_hits += hits
            total_recommendations += len(rec)

            unique_recommended.update(rec)
            top_recommended.update(rec)

            pop_values = [
                popularity_counts.get(
                    x,
                    0
                )
                for x in rec
            ]

            popularity_sum += (
                sum(pop_values) /
                len(pop_values)
                if pop_values
                else 0.0
            )

            # Content diversity uses CB graph.
            diversity_sum += (
                intra_list_diversity(
                    rec,
                    cb
                )
            )

            novelty_sum += novelty(
                rec,
                popularity_counts,
                len(train)
            )

            per_user_rows.append({
                "model": model_name,
                "user_id": user_id,
                "recommendation_count": len(rec),
                "hit_count_at_10": hits,
                "hit": int(hits > 0),
                "average_train_rating": (
                    sum(profile.values()) /
                    len(profile)
                    if profile
                    else 0.0
                ),
                "recommendation_popularity_mean": (
                    sum(pop_values) /
                    len(pop_values)
                    if pop_values
                    else 0.0
                ),
                "novelty_at_10": novelty(
                    rec,
                    popularity_counts,
                    len(train)
                ),
                "intra_list_diversity": (
                    intra_list_diversity(
                        rec,
                        cb
                    )
                ),
            })

        evaluated = sum(
            1
            for u in test
            if u in train
        )

        coverage = (
            len(unique_recommended) /
            len(popularity_counts)
            if popularity_counts
            else 0.0
        )

        hit_rate = (
            users_with_hit / evaluated
            if evaluated
            else 0.0
        )

        avg_hits = (
            total_hits / evaluated
            if evaluated
            else 0.0
        )

        avg_diversity = (
            diversity_sum / evaluated
            if evaluated
            else 0.0
        )

        avg_novelty = (
            novelty_sum / evaluated
            if evaluated
            else 0.0
        )

        avg_popularity = (
            popularity_sum / evaluated
            if evaluated
            else 0.0
        )

        # Share of recommendations occupied by top 1% popular items.
        n_top = max(
            1,
            math.ceil(
                len(popularity_counts) * 0.01
            )
        )

        top_1pct = set(
            popularity_ranking[:n_top]
        )

        top1pct_recs = sum(
            count
            for book_id, count
            in top_recommended.items()
            if book_id in top_1pct
        )

        concentration = (
            top1pct_recs /
            total_recommendations
            if total_recommendations
            else 0.0
        )

        summary.append({
            "model": model_name,
            "evaluated_users": evaluated,
            "unique_recommended_items": len(
                unique_recommended
            ),
            "catalog_items_seen_in_train": len(
                popularity_counts
            ),
            "catalog_coverage": coverage,
            "users_with_at_least_one_hit": users_with_hit,
            "hit_rate_at_10": hit_rate,
            "average_hits_at_10": avg_hits,
            "average_intra_list_diversity": avg_diversity,
            "average_novelty_at_10": avg_novelty,
            "average_recommended_item_popularity": avg_popularity,
            "top_1_percent_popularity_share": concentration,
        })

        for rank, (book_id, count) in enumerate(
            top_recommended.most_common(20),
            start=1
        ):
            concentration_rows.append({
                "model": model_name,
                "rank": rank,
                "book_id": book_id,
                "recommendation_count": count,
                "recommendation_share": (
                    count /
                    total_recommendations
                    if total_recommendations
                    else 0.0
                ),
                "train_popularity": popularity_counts.get(
                    book_id,
                    0
                ),
            })

    # --------------------------------------------------------
    # 3. Save summary
    # --------------------------------------------------------

    print("\n3. Menyimpan hasil...")

    with (
        OUT / "error_analysis_summary.csv"
    ).open(
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as f:

        fields = list(summary[0].keys())
        writer = csv.DictWriter(
            f,
            fieldnames=fields
        )
        writer.writeheader()
        writer.writerows(summary)

    with (
        OUT / "per_user_error_analysis.csv"
    ).open(
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as f:

        fields = list(per_user_rows[0].keys())
        writer = csv.DictWriter(
            f,
            fieldnames=fields
        )
        writer.writeheader()
        writer.writerows(per_user_rows)

    with (
        OUT / "top_recommended_books.csv"
    ).open(
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as f:

        fields = list(concentration_rows[0].keys())
        writer = csv.DictWriter(
            f,
            fieldnames=fields
        )
        writer.writeheader()
        writer.writerows(concentration_rows)

    # --------------------------------------------------------
    # 4. Combine final metrics if available
    # --------------------------------------------------------

    final_metrics = (
        FINAL_DIR /
        "final_model_metrics.csv"
    )

    comparison_rows = []

    if final_metrics.exists():
        with final_metrics.open(
            "r",
            encoding="utf-8-sig",
            newline=""
        ) as f:
            final_rows = list(
                csv.DictReader(f)
            )

        for row in final_rows:
            model = row["model"]

            summary_match = next(
                (
                    x for x in summary
                    if x["model"] == model
                ),
                None
            )

            if summary_match:
                comparison_rows.append({
                    "model": model,
                    "k": row["k"],
                    "precision_at_k": row[
                        "precision_at_k"
                    ],
                    "recall_at_k": row[
                        "recall_at_k"
                    ],
                    "ndcg_at_k": row[
                        "ndcg_at_k"
                    ],
                    "catalog_coverage": summary_match[
                        "catalog_coverage"
                    ],
                    "hit_rate_at_10": summary_match[
                        "hit_rate_at_10"
                    ],
                    "average_intra_list_diversity": summary_match[
                        "average_intra_list_diversity"
                    ],
                    "average_novelty_at_10": summary_match[
                        "average_novelty_at_10"
                    ],
                    "top_1_percent_popularity_share": summary_match[
                        "top_1_percent_popularity_share"
                    ],
                })

    if comparison_rows:
        with (
            OUT / "final_performance_plus_quality.csv"
        ).open(
            "w",
            encoding="utf-8-sig",
            newline=""
        ) as f:

            fields = list(
                comparison_rows[0].keys()
            )

            writer = csv.DictWriter(
                f,
                fieldnames=fields
            )

            writer.writeheader()
            writer.writerows(
                comparison_rows
            )

    # --------------------------------------------------------
    # 5. README
    # --------------------------------------------------------

    readme = f"""14 - ERROR ANALYSIS, COVERAGE & DIVERSITY

Locked Hybrid alpha:
{alpha:.2f}

Purpose:
Analyze recommendation quality beyond Precision/Recall/NDCG.

Metrics:
1. Catalog coverage
   Unique recommended books / books observed in TRAIN.

2. Hit rate @10
   Fraction of evaluated users receiving at least one hit
   in the top-10 recommendations.

3. Average hits @10
   Average number of TEST items appearing in top-10.

4. Intra-list diversity
   Average pairwise content distance among recommendations.
   Content similarity is approximated from content_neighbors.csv.

5. Novelty @10
   Average -log2(popularity probability).
   Higher means recommendations are less popular / more novel.

6. Top 1% popularity share
   Fraction of all recommendations occupied by the most
   popular 1% of catalog items. Higher indicates stronger
   concentration/popularity bias.

Important:
This stage does not tune or change the models.
The final TEST metrics remain those produced in Stage 13.

Files:
- error_analysis_summary.csv
- per_user_error_analysis.csv
- top_recommended_books.csv
- final_performance_plus_quality.csv (if Stage 13 metrics exist)
- README_error_analysis.txt
"""

    (
        OUT / "README_error_analysis.txt"
    ).write_text(
        readme,
        encoding="utf-8"
    )

    print(
        f"Output folder: {OUT}"
    )

    print(
        f"Total time: "
        f"{(time.time()-start)/60:.2f} minutes"
    )

    print("\nFiles:")
    print("  - error_analysis_summary.csv")
    print("  - per_user_error_analysis.csv")
    print("  - top_recommended_books.csv")
    print("  - final_performance_plus_quality.csv")
    print("  - README_error_analysis.txt")


if __name__ == "__main__":
    main()
