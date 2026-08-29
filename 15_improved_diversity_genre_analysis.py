import csv
import gzip
import math
import re
import time
from collections import Counter, defaultdict
from pathlib import Path

# ============================================================
# 15 - IMPROVED DIVERSITY & GENRE ANALYSIS
# ============================================================
#
# Tujuan:
# Memperbaiki analisis diversity tahap 14 dan menambahkan:
#   - Genre diversity
#   - Author diversity
#   - Unique genre count
#   - Long-tail exposure
#   - Popularity distribution
#   - Novelty
#   - Catalog coverage
#   - Recommendation overlap antar model
#
# PENTING:
# Diversity TIDAK lagi dihitung dari content_neighbors.csv.
# Kita menggunakan metadata buku secara langsung.
#
# Model:
#   Popularity
#   Item-CF
#   Content-Based
#   Hybrid (alpha locked dari validation)
#
# Test:
#   07_train_test_split/test.csv.gz
#
# Profile:
#   07_train_test_split/train.csv.gz
#
# Tidak ada tuning model pada tahap ini.
# ============================================================

BASE = Path(__file__).resolve().parent

DATASET = BASE / "06_dataset_final"
SPLIT = BASE / "07_train_test_split"
CF_DIR = BASE / "09_collaborative_filtering"
CB_DIR = BASE / "10_content_based"
VALIDATION = BASE / "12_validation"
OUT = BASE / "15_improved_analysis"

OUT.mkdir(parents=True, exist_ok=True)

TRAIN = SPLIT / "train.csv.gz"
TEST = SPLIT / "test.csv.gz"
BOOKS = DATASET / "final_books_corrected.csv"

CF_GRAPH = CF_DIR / "item_neighbors.csv"
CB_GRAPH = CB_DIR / "content_neighbors.csv"
BEST_ALPHA = VALIDATION / "best_alpha.csv"

TOP_K = 10
TOP_CANDIDATES = 100


# ------------------------------------------------------------
# Utility
# ------------------------------------------------------------

def norm_col(name):
    return re.sub(
        r"[^a-z0-9]+",
        "_",
        str(name).lower()
    ).strip("_")


def find_column(
    fieldnames,
    candidates
):
    normalized = {
        norm_col(x): x
        for x in fieldnames
    }

    # Exact normalized match.
    for candidate in candidates:
        key = norm_col(candidate)
        if key in normalized:
            return normalized[key]

    # Partial match.
    for field in fieldnames:
        nf = norm_col(field)
        for candidate in candidates:
            nc = norm_col(candidate)
            if nc in nf or nf in nc:
                return field

    return None


def split_multi_value(value):
    if value is None:
        return []

    text = str(value).strip()

    if not text:
        return []

    # Goodreads fields can appear as:
    # "Fantasy, Fiction, Magic"
    # "['Fantasy', 'Fiction']"
    text = text.strip("[]")

    parts = re.split(
        r"\s*,\s*|\s*\|\s*|;\s*",
        text
    )

    result = []

    for p in parts:
        p = p.strip(
            " '\""
        )

        if p:
            result.append(p)

    return result


def load_profiles(path):
    profiles = defaultdict(dict)

    with gzip.open(
        path,
        "rt",
        encoding="utf-8"
    ) as f:

        for row in csv.DictReader(f):

            user = row["user_id"].strip()
            book = row["book_id"].strip()

            if user and book:
                profiles[user][book] = float(
                    row["rating"]
                )

    return profiles


def load_test(path):
    targets = defaultdict(set)

    with gzip.open(
        path,
        "rt",
        encoding="utf-8"
    ) as f:

        for row in csv.DictReader(f):

            user = row["user_id"].strip()
            book = row["book_id"].strip()

            if user and book:
                targets[user].add(book)

    return targets


def load_graph(path):
    graph = defaultdict(list)

    with path.open(
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as f:

        for row in csv.DictReader(f):

            a = row["book_id"].strip()
            b = row["neighbor_book_id"].strip()
            sim = float(row["similarity"])

            if a and b and sim > 0:
                graph[a].append(
                    (b, sim)
                )

    return graph


def load_books(path):
    """
    Autodetect metadata columns.
    """

    books = {}

    if not path.exists():
        raise FileNotFoundError(
            f"Metadata buku tidak ditemukan:\n{path}"
        )

    with path.open(
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as f:

        reader = csv.DictReader(f)

        fields = reader.fieldnames or []

        id_col = find_column(
            fields,
            [
                "book_id",
                "id",
                "work_id",
                "bookid",
            ]
        )

        title_col = find_column(
            fields,
            [
                "title",
                "book_title",
                "name",
            ]
        )

        author_col = find_column(
            fields,
            [
                "author",
                "authors",
                "author_name",
            ]
        )

        genre_col = find_column(
            fields,
            [
                "popular_shelves",
                "genres",
                "genre",
                "categories",
                "category",
                "shelves",
                "tags",
            ]
        )

        language_col = find_column(
            fields,
            [
                "language_code",
                "language",
                "languages",
            ]
        )

        ratings_count_col = find_column(
            fields,
            [
                "ratings_count",
                "rating_count",
                "num_ratings",
                "ratings",
            ]
        )

        print("\nMetadata columns detected:")
        print("  ID          :", id_col)
        print("  Title       :", title_col)
        print("  Author      :", author_col)
        print("  Genre/Tags  :", genre_col)
        print("  Language    :", language_col)
        print("  Ratings cnt :", ratings_count_col)

        if not id_col:
            raise ValueError(
                "Kolom book_id/id tidak ditemukan "
                "di final_books_corrected.csv"
            )

        for row in reader:

            book_id = str(
                row.get(id_col, "")
            ).strip()

            if not book_id:
                continue

            title = (
                str(row.get(title_col, ""))
                if title_col
                else ""
            )

            author = (
                str(row.get(author_col, ""))
                if author_col
                else ""
            )

            genre_raw = (
                row.get(genre_col, "")
                if genre_col
                else ""
            )

            genres = split_multi_value(
                genre_raw
            )

            language = (
                str(
                    row.get(
                        language_col,
                        ""
                    )
                ).strip()
                if language_col
                else ""
            )

            try:
                ratings_count = float(
                    row.get(
                        ratings_count_col,
                        0
                    )
                    or 0
                )
            except Exception:
                ratings_count = 0.0

            books[book_id] = {
                "title": title,
                "author": author,
                "genres": genres,
                "language": language,
                "ratings_count": ratings_count,
            }

    print(
        f"Metadata loaded: {len(books):,} books"
    )

    return books


def get_alpha():
    with BEST_ALPHA.open(
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as f:
        row = next(
            csv.DictReader(f)
        )

    return float(
        row["best_alpha"]
    )


# ------------------------------------------------------------
# Recommendation generation
# ------------------------------------------------------------

def build_popularity(train):
    counts = Counter()

    for profile in train.values():
        for book in profile:
            counts[book] += 1

    ranking = [
        book
        for book, _
        in counts.most_common()
    ]

    return counts, ranking


def score_profile(
    profile,
    graph
):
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
                scores[candidate] += (
                    sim * weight
                )

    ranked = sorted(
        scores.items(),
        key=lambda x: (
            -x[1],
            x[0]
        )
    )

    return dict(
        ranked[:TOP_CANDIDATES]
    )


def normalize(scores):
    if not scores:
        return {}

    lo = min(
        scores.values()
    )

    hi = max(
        scores.values()
    )

    if lo == hi:
        return {
            k: 1.0
            for k in scores
        }

    return {
        k: (
            (v - lo) /
            (hi - lo)
        )
        for k, v in scores.items()
    }


def recommend_cf(
    profile,
    graph
):
    scores = score_profile(
        profile,
        graph
    )

    return [
        b
        for b, _
        in sorted(
            scores.items(),
            key=lambda x: (
                -x[1],
                x[0]
            )
        )[:TOP_K]
    ]


def recommend_cb(
    profile,
    graph
):
    scores = score_profile(
        profile,
        graph
    )

    return [
        b
        for b, _
        in sorted(
            scores.items(),
            key=lambda x: (
                -x[1],
                x[0]
            )
        )[:TOP_K]
    ]


def recommend_hybrid(
    profile,
    cf,
    cb,
    alpha
):
    cf_scores = normalize(
        score_profile(
            profile,
            cf
        )
    )

    cb_scores = normalize(
        score_profile(
            profile,
            cb
        )
    )

    candidates = (
        set(cf_scores) |
        set(cb_scores)
    )

    candidates -= set(profile)

    scores = {}

    for book in candidates:
        scores[book] = (
            alpha *
            cf_scores.get(
                book,
                0.0
            )
            +
            (1.0 - alpha) *
            cb_scores.get(
                book,
                0.0
            )
        )

    return [
        b
        for b, _
        in sorted(
            scores.items(),
            key=lambda x: (
                -x[1],
                x[0]
            )
        )[:TOP_K]
    ]


def recommend_popularity(
    profile,
    ranking
):
    known = set(profile)

    return [
        b
        for b in ranking
        if b not in known
    ][:TOP_K]


# ------------------------------------------------------------
# Diversity
# ------------------------------------------------------------

def genre_diversity(
    recommendations,
    books
):
    """
    Number of unique genres / total genre assignments.

    Also returns number of unique genres.
    """

    all_genres = []

    for book in recommendations:
        metadata = books.get(
            book,
            {}
        )

        all_genres.extend(
            metadata.get(
                "genres",
                []
            )
        )

    unique = set(
        all_genres
    )

    if not all_genres:
        return 0.0, 0

    return (
        len(unique) /
        len(all_genres),
        len(unique)
    )


def author_diversity(
    recommendations,
    books
):
    authors = []

    for book in recommendations:

        author = str(
            books.get(
                book,
                {}
            ).get(
                "author",
                ""
            )
        ).strip()

        if author:
            authors.append(
                author
            )

    if not authors:
        return 0.0, 0

    unique = len(
        set(authors)
    )

    return (
        unique /
        len(authors),
        unique
    )


def genre_pairwise_diversity(
    recommendations,
    books
):
    """
    Jaccard distance between genre sets.

    This is a metadata-based diversity metric.
    If genre metadata is missing for both books, the pair is skipped.
    """

    genre_sets = []

    for book in recommendations:

        genres = set(
            books.get(
                book,
                {}
            ).get(
                "genres",
                []
            )
        )

        if genres:
            genre_sets.append(
                genres
            )

    if len(genre_sets) < 2:
        return 0.0

    distances = []

    for i in range(
        len(genre_sets)
    ):
        for j in range(
            i + 1,
            len(genre_sets)
        ):

            a = genre_sets[i]
            b = genre_sets[j]

            union = a | b

            if not union:
                continue

            similarity = (
                len(a & b) /
                len(union)
            )

            distances.append(
                1.0 - similarity
            )

    if not distances:
        return 0.0

    return (
        sum(distances) /
        len(distances)
    )


def novelty(
    recommendations,
    popularity_counts,
    total_users
):
    if not recommendations:
        return 0.0

    values = []

    for book in recommendations:

        count = popularity_counts.get(
            book,
            0
        )

        if count <= 0:
            values.append(
                math.log2(
                    max(
                        total_users,
                        2
                    )
                )
            )
        else:
            p = (
                count /
                total_users
            )

            values.append(
                -math.log2(p)
            )

    return (
        sum(values) /
        len(values)
    )


def long_tail_share(
    recommendations,
    popularity_counts,
    top_fraction=0.20
):
    """
    Long-tail exposure:
    Fraction of recommended items outside the top X%
    of TRAIN popularity.

    Higher = more long-tail exposure.
    """

    ranking = [
        b
        for b, _
        in popularity_counts.most_common()
    ]

    if not ranking:
        return 0.0

    cutoff = max(
        1,
        int(
            len(ranking) *
            top_fraction
        )
    )

    head = set(
        ranking[:cutoff]
    )

    return (
        sum(
            b not in head
            for b in recommendations
        )
        / len(recommendations)
        if recommendations
        else 0.0
    )


# ------------------------------------------------------------
# Overlap
# ------------------------------------------------------------

def pairwise_overlap(
    recommendation_sets
):
    names = list(
        recommendation_sets
    )

    rows = []

    for i in range(
        len(names)
    ):
        for j in range(
            i + 1,
            len(names)
        ):

            a_name = names[i]
            b_name = names[j]

            a = recommendation_sets[
                a_name
            ]

            b = recommendation_sets[
                b_name
            ]

            union = a | b

            jaccard = (
                len(a & b) /
                len(union)
                if union
                else 0.0
            )

            rows.append({
                "model_a": a_name,
                "model_b": b_name,
                "intersection_size": len(
                    a & b
                ),
                "union_size": len(
                    union
                ),
                "jaccard_overlap": jaccard,
            })

    return rows


# ------------------------------------------------------------
# Main
# ------------------------------------------------------------

def main():

    start = time.time()

    print("=" * 70)
    print("15 - IMPROVED DIVERSITY & GENRE ANALYSIS")
    print("=" * 70)

    print("\n1. Membaca data...")
    train = load_profiles(
        TRAIN
    )

    test = load_test(
        TEST
    )

    books = load_books(
        BOOKS
    )

    cf = load_graph(
        CF_GRAPH
    )

    cb = load_graph(
        CB_GRAPH
    )

    alpha = get_alpha()

    popularity_counts, popularity_ranking = build_popularity(
        train
    )

    print(
        f"Locked alpha: {alpha:.2f}"
    )

    model_names = [
        "Popularity",
        "Item-CF",
        "Content-Based",
        f"Hybrid_alpha_{alpha:.2f}",
    ]

    recommendation_functions = {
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

    # Global collections.
    model_unique = {
        name: set()
        for name in model_names
    }

    model_total = {
        name: 0
        for name in model_names
    }

    model_hits = {
        name: 0
        for name in model_names
    }

    model_hit_users = {
        name: 0
        for name in model_names
    }

    model_genre_diversity = {
        name: 0.0
        for name in model_names
    }

    model_genre_unique = {
        name: 0.0
        for name in model_names
    }

    model_author_diversity = {
        name: 0.0
        for name in model_names
    }

    model_author_unique = {
        name: 0.0
        for name in model_names
    }

    model_pairwise_genre_diversity = {
        name: 0.0
        for name in model_names
    }

    model_novelty = {
        name: 0.0
        for name in model_names
    }

    model_longtail = {
        name: 0.0
        for name in model_names
    }

    model_top20 = {
        name: 0.0
        for name in model_names
    }

    evaluated = 0

    # Per-user quality output.
    per_user = []

    # Top recommendation frequency.
    recommendation_counter = {
        name: Counter()
        for name in model_names
    }

    # --------------------------------------------------------
    # 2. Analyze every test user
    # --------------------------------------------------------

    print(
        "\n2. Menghitung diversity & quality..."
    )

    for index, user_id in enumerate(
        sorted(test),
        start=1
    ):

        if user_id not in train:
            continue

        evaluated += 1

        profile = train[user_id]
        relevant = test[user_id]

        recommendations = {}

        for model_name in model_names:
            recommendations[
                model_name
            ] = recommendation_functions[
                model_name
            ](profile)

        for model_name in model_names:

            rec = recommendations[
                model_name
            ]

            hits = sum(
                book in relevant
                for book in rec
            )

            if hits > 0:
                model_hit_users[
                    model_name
                ] += 1

            model_hits[
                model_name
            ] += hits

            model_total[
                model_name
            ] += len(rec)

            model_unique[
                model_name
            ].update(rec)

            recommendation_counter[
                model_name
            ].update(rec)

            gd, gu = genre_diversity(
                rec,
                books
            )

            ad, au = author_diversity(
                rec,
                books
            )

            gpd = genre_pairwise_diversity(
                rec,
                books
            )

            nov = novelty(
                rec,
                popularity_counts,
                len(train)
            )

            lt = long_tail_share(
                rec,
                popularity_counts,
                0.20
            )

            top20 = 1.0 - lt

            model_genre_diversity[
                model_name
            ] += gd

            model_genre_unique[
                model_name
            ] += gu

            model_author_diversity[
                model_name
            ] += ad

            model_author_unique[
                model_name
            ] += au

            model_pairwise_genre_diversity[
                model_name
            ] += gpd

            model_novelty[
                model_name
            ] += nov

            model_longtail[
                model_name
            ] += lt

            model_top20[
                model_name
            ] += top20

            per_user.append({
                "user_id": user_id,
                "model": model_name,
                "recommendation_count": len(rec),
                "hit_count_at_10": hits,
                "hit": int(hits > 0),
                "unique_genres_at_10": gu,
                "genre_diversity_ratio": gd,
                "unique_authors_at_10": au,
                "author_diversity_ratio": ad,
                "genre_pairwise_diversity": gpd,
                "novelty_at_10": nov,
                "long_tail_share_at_10": lt,
                "top_20_percent_popularity_share": top20,
            })

        if index % 5000 == 0:
            print(
                f"  processed users: "
                f"{index:,}"
            )

    # --------------------------------------------------------
    # 3. Summary
    # --------------------------------------------------------

    summary = []

    catalog_size = len(
        popularity_counts
    )

    for model_name in model_names:

        total = model_total[
            model_name
        ]

        coverage = (
            len(
                model_unique[
                    model_name
                ]
            )
            / catalog_size
            if catalog_size
            else 0.0
        )

        hit_rate = (
            model_hit_users[
                model_name
            ]
            / evaluated
            if evaluated
            else 0.0
        )

        summary.append({
            "model": model_name,
            "evaluated_users": evaluated,
            "unique_recommended_items": len(
                model_unique[
                    model_name
                ]
            ),
            "catalog_items_in_train": catalog_size,
            "catalog_coverage": coverage,
            "hit_rate_at_10": hit_rate,
            "average_hits_at_10": (
                model_hits[
                    model_name
                ] / evaluated
                if evaluated
                else 0.0
            ),
            "average_unique_genres_at_10": (
                model_genre_unique[
                    model_name
                ] / evaluated
                if evaluated
                else 0.0
            ),
            "average_genre_diversity_ratio": (
                model_genre_diversity[
                    model_name
                ] / evaluated
                if evaluated
                else 0.0
            ),
            "average_unique_authors_at_10": (
                model_author_unique[
                    model_name
                ] / evaluated
                if evaluated
                else 0.0
            ),
            "average_author_diversity_ratio": (
                model_author_diversity[
                    model_name
                ] / evaluated
                if evaluated
                else 0.0
            ),
            "average_genre_pairwise_diversity": (
                model_pairwise_genre_diversity[
                    model_name
                ] / evaluated
                if evaluated
                else 0.0
            ),
            "average_novelty_at_10": (
                model_novelty[
                    model_name
                ] / evaluated
                if evaluated
                else 0.0
            ),
            "average_long_tail_share_at_10": (
                model_longtail[
                    model_name
                ] / evaluated
                if evaluated
                else 0.0
            ),
            "average_top_20_percent_popularity_share": (
                model_top20[
                    model_name
                ] / evaluated
                if evaluated
                else 0.0
            ),
        })

    # --------------------------------------------------------
    # 4. Save summary
    # --------------------------------------------------------

    summary_path = (
        OUT /
        "improved_quality_summary.csv"
    )

    with summary_path.open(
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as f:

        fields = list(
            summary[0].keys()
        )

        writer = csv.DictWriter(
            f,
            fieldnames=fields
        )

        writer.writeheader()
        writer.writerows(summary)

    # --------------------------------------------------------
    # 5. Save per-user analysis
    # --------------------------------------------------------

    per_user_path = (
        OUT /
        "per_user_diversity_analysis.csv"
    )

    with per_user_path.open(
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as f:

        fields = list(
            per_user[0].keys()
        )

        writer = csv.DictWriter(
            f,
            fieldnames=fields
        )

        writer.writeheader()
        writer.writerows(per_user)

    # --------------------------------------------------------
    # 6. Top recommended books
    # --------------------------------------------------------

    top_rows = []

    for model_name in model_names:

        for rank, (
            book_id,
            count
        ) in enumerate(
            recommendation_counter[
                model_name
            ].most_common(30),
            start=1
        ):

            top_rows.append({
                "model": model_name,
                "rank": rank,
                "book_id": book_id,
                "recommendation_count": count,
                "recommendation_share": (
                    count /
                    model_total[
                        model_name
                    ]
                    if model_total[
                        model_name
                    ]
                    else 0.0
                ),
                "train_popularity": popularity_counts.get(
                    book_id,
                    0
                ),
                "title": books.get(
                    book_id,
                    {}
                ).get(
                    "title",
                    ""
                ),
                "author": books.get(
                    book_id,
                    {}
                ).get(
                    "author",
                    ""
                ),
                "genres": " | ".join(
                    books.get(
                        book_id,
                        {}
                    ).get(
                        "genres",
                        []
                    )
                ),
            })

    top_path = (
        OUT /
        "top_recommended_books_detailed.csv"
    )

    with top_path.open(
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as f:

        fields = list(
            top_rows[0].keys()
        )

        writer = csv.DictWriter(
            f,
            fieldnames=fields
        )

        writer.writeheader()
        writer.writerows(top_rows)

    # --------------------------------------------------------
    # 7. Pairwise model overlap
    # --------------------------------------------------------

    # Global top-100 recommendation sets by model.
    global_sets = {}

    for model_name in model_names:
        global_sets[
            model_name
        ] = set(
            recommendation_counter[
                model_name
            ].most_common(100)
        )

        global_sets[
            model_name
        ] = {
            x[0]
            for x in global_sets[
                model_name
            ]
        }

    overlap_rows = pairwise_overlap(
        global_sets
    )

    overlap_path = (
        OUT /
        "model_recommendation_overlap.csv"
    )

    with overlap_path.open(
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as f:

        fields = list(
            overlap_rows[0].keys()
        )

        writer = csv.DictWriter(
            f,
            fieldnames=fields
        )

        writer.writeheader()
        writer.writerows(
            overlap_rows
        )

    # --------------------------------------------------------
    # 8. Final performance + improved quality
    # --------------------------------------------------------

    final_metrics = (
        BASE /
        "13_final_evaluation" /
        "final_model_metrics.csv"
    )

    if final_metrics.exists():

        with final_metrics.open(
            "r",
            encoding="utf-8-sig",
            newline=""
        ) as f:

            performance = list(
                csv.DictReader(f)
            )

        merged = []

        for row in performance:

            quality = next(
                (
                    x
                    for x in summary
                    if x["model"] ==
                    row["model"]
                ),
                None
            )

            if quality:
                merged.append({
                    "model": row["model"],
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
                    "catalog_coverage": quality[
                        "catalog_coverage"
                    ],
                    "hit_rate_at_10": quality[
                        "hit_rate_at_10"
                    ],
                    "average_unique_genres_at_10": quality[
                        "average_unique_genres_at_10"
                    ],
                    "average_genre_diversity_ratio": quality[
                        "average_genre_diversity_ratio"
                    ],
                    "average_unique_authors_at_10": quality[
                        "average_unique_authors_at_10"
                    ],
                    "average_author_diversity_ratio": quality[
                        "average_author_diversity_ratio"
                    ],
                    "average_genre_pairwise_diversity": quality[
                        "average_genre_pairwise_diversity"
                    ],
                    "average_novelty_at_10": quality[
                        "average_novelty_at_10"
                    ],
                    "average_long_tail_share_at_10": quality[
                        "average_long_tail_share_at_10"
                    ],
                    "average_top_20_percent_popularity_share": quality[
                        "average_top_20_percent_popularity_share"
                    ],
                })

        if merged:

            merged_path = (
                OUT /
                "final_performance_plus_improved_quality.csv"
            )

            with merged_path.open(
                "w",
                encoding="utf-8-sig",
                newline=""
            ) as f:

                fields = list(
                    merged[0].keys()
                )

                writer = csv.DictWriter(
                    f,
                    fieldnames=fields
                )

                writer.writeheader()
                writer.writerows(merged)

    # --------------------------------------------------------
    # 9. README
    # --------------------------------------------------------

    readme = f"""15 - IMPROVED DIVERSITY & GENRE ANALYSIS

Locked Hybrid alpha:
{alpha:.2f}

Purpose:
Improve the quality analysis after Stage 14.

Important correction:
Diversity is NOT estimated by treating missing edges in
content_neighbors.csv as maximum distance.

Instead, this stage uses actual book metadata.

Metrics:
1. Catalog coverage
2. Hit rate @10
3. Average hits @10
4. Unique genres @10
5. Genre diversity ratio
6. Unique authors @10
7. Author diversity ratio
8. Genre pairwise diversity
9. Novelty @10
10. Long-tail share @10
11. Top-20%-popularity share
12. Model recommendation overlap

Genre pairwise diversity:
Average Jaccard distance between genre sets of recommended books.

Genre diversity ratio:
Unique genres / total genre assignments in the recommendation list.

Author diversity ratio:
Unique authors / number of recommendations.

Novelty:
Average -log2(popularity probability), where popularity is based
on TRAIN interactions.

Long-tail share:
Fraction of recommendations outside the top 20% of TRAIN-popular
books.

Top-20% popularity share:
Fraction of recommendations belonging to the top 20% most popular
books in TRAIN.

No model parameters are tuned here.
The final TEST metrics from Stage 13 remain unchanged.

Outputs:
- improved_quality_summary.csv
- per_user_diversity_analysis.csv
- top_recommended_books_detailed.csv
- model_recommendation_overlap.csv
- final_performance_plus_improved_quality.csv
- README_improved_analysis.txt
"""

    (
        OUT /
        "README_improved_analysis.txt"
    ).write_text(
        readme,
        encoding="utf-8"
    )

    print("\n" + "=" * 70)
    print("15 - IMPROVED ANALYSIS SELESAI")
    print("=" * 70)

    print(
        f"Output folder: {OUT}"
    )

    print(
        f"Total time: "
        f"{(time.time()-start)/60:.2f} minutes"
    )

    print("\nFiles:")
    print("  - improved_quality_summary.csv")
    print("  - per_user_diversity_analysis.csv")
    print("  - top_recommended_books_detailed.csv")
    print("  - model_recommendation_overlap.csv")
    print("  - final_performance_plus_improved_quality.csv")
    print("  - README_improved_analysis.txt")


if __name__ == "__main__":
    main()
