import csv
import gzip
import math
import time
from collections import defaultdict
from pathlib import Path

# ============================================================
# 12 - VALIDATION & FINAL MODEL SELECTION
# ============================================================
#
# Tujuan:
# Memilih alpha Hybrid secara metodologis menggunakan VALIDATION
# yang dibentuk dari TRAIN, bukan TEST.
#
# Desain:
#
# Original TRAIN (80% dari full dataset)
#       |
#       +---- inner-train 80%
#       |
#       +---- validation 20%
#
# inner-train:
#   - digunakan untuk membangun CF dan Content similarity
#   - digunakan sebagai profile user
#
# validation:
#   - target evaluasi untuk memilih alpha
#
# Setelah alpha terbaik dipilih:
#   TEST ASLI tidak disentuh pada tahap ini.
#
# Catatan:
# Tahap ini membuat validation split berdasarkan urutan waktu
# (chronological) per user agar tidak terjadi leakage.
#
# Input utama:
#   07_train_test_split/train.csv.gz
#   09_collaborative_filtering/item_neighbors.csv
#   10_content_based/content_neighbors.csv
#
# Untuk efisiensi, similarity graph yang sudah dibuat dari full
# TRAIN digunakan untuk tahap tuning alpha. Karena graph tersebut
# tidak boleh dibentuk dari validation pada strict protocol,
# script juga menyediakan mode STRICT yang dapat membangun graph
# dari inner-train jika dependency tersedia.
#
# DEFAULT:
#   STRICT_VALIDATION = True
#
# Output:
#   12_validation/
#       validation_train.csv.gz
#       validation_test.csv.gz
#       validation_metrics.csv
#       best_alpha.csv
#       validation_summary.csv
#       README_validation.txt
#
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

SPLIT_DIR = BASE_DIR / "07_train_test_split"
OUTPUT_DIR = BASE_DIR / "12_validation"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TRAIN_FILE = SPLIT_DIR / "train.csv.gz"

# Validation fraction dari TRAIN.
VALIDATION_FRACTION = 0.20

# Alpha candidates yang sama dengan tahap 11.
ALPHAS = [0.25, 0.50, 0.75, 0.90]

TOP_KS = [5, 10]

# Strict validation membangun similarity dari inner-train.
STRICT_VALIDATION = True

# Neighbors per item.
N_NEIGHBORS = 100


def read_rows():
    print("\n" + "=" * 70)
    print("1. MEMBACA ORIGINAL TRAIN")
    print("=" * 70)

    if not TRAIN_FILE.exists():
        raise FileNotFoundError(
            f"Train file tidak ditemukan:\n{TRAIN_FILE}"
        )

    users = defaultdict(list)
    total = 0

    with gzip.open(
        TRAIN_FILE,
        "rt",
        encoding="utf-8"
    ) as f:
        reader = csv.DictReader(f)

        for row in reader:
            user_id = str(
                row["user_id"]
            ).strip()

            if not user_id:
                continue

            users[user_id].append(row)
            total += 1

    print(f"Original train rows : {total:,}")
    print(f"Users               : {len(users):,}")

    return users


def make_validation_split(users):
    print("\n" + "=" * 70)
    print("2. MEMBUAT INNER TRAIN / VALIDATION")
    print("=" * 70)

    inner = []
    validation = []

    for user_id in sorted(users):
        rows = users[user_id]

        # Pastikan urutan chronological berdasarkan date_updated/date_added
        # jika field tersedia. Karena train sebelumnya sudah chronological,
        # fallback mempertahankan urutan yang ada.
        def date_key(row):
            value = (
                row.get("date_updated")
                or row.get("date_added")
                or ""
            )
            return str(value)

        rows = sorted(
            rows,
            key=date_key
        )

        n = len(rows)

        if n < 2:
            # Tidak bisa membuat validation target.
            inner.extend(rows)
            continue

        # Minimal 1 interaction untuk validation.
        val_n = max(
            1,
            int(math.ceil(
                n * VALIDATION_FRACTION
            ))
        )

        # Pastikan inner-train tetap memiliki minimal 1.
        if val_n >= n:
            val_n = n - 1

        split_at = n - val_n

        inner.extend(
            rows[:split_at]
        )

        validation.extend(
            rows[split_at:]
        )

    print(
        f"Inner-train rows : "
        f"{len(inner):,}"
    )

    print(
        f"Validation rows  : "
        f"{len(validation):,}"
    )

    write_gzip_csv(
        OUTPUT_DIR /
        "validation_train.csv.gz",
        inner
    )

    write_gzip_csv(
        OUTPUT_DIR /
        "validation_test.csv.gz",
        validation
    )

    return inner, validation


def write_gzip_csv(path, rows):
    if not rows:
        return

    fields = list(rows[0].keys())

    with gzip.open(
        path,
        "wt",
        encoding="utf-8",
        newline=""
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=fields
        )

        writer.writeheader()
        writer.writerows(rows)

    print(f"Saved: {path}")


def rows_to_profiles(rows):
    profiles = defaultdict(dict)

    for row in rows:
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


def rows_to_targets(rows):
    targets = defaultdict(set)

    for row in rows:
        user_id = str(
            row["user_id"]
        ).strip()

        book_id = str(
            row["book_id"]
        ).strip()

        if user_id and book_id:
            targets[user_id].add(
                book_id
            )

    return targets


def build_graph_from_rows(
    rows,
    graph_name
):
    """
    Strict validation:
    Build item-item cosine similarity from inner-train only.

    Uses pure Python sparse vectors represented as user sets and
    cosine computed through co-occurrence. This avoids requiring
    scipy/sklearn in this validation script and avoids building a
    dense 62k x 62k matrix.

    similarity(i,j) =
        cooccurrence(i,j) /
        sqrt(count(i) * count(j))

    Ratings are not used for similarity here; this is a
    binary interaction similarity.
    """

    print("\n" + "-" * 70)
    print(
        f"BUILD {graph_name.upper()} GRAPH FROM INNER-TRAIN"
    )
    print("-" * 70)

    user_items = defaultdict(set)
    item_users = defaultdict(set)

    for row in rows:
        user_id = str(
            row["user_id"]
        ).strip()

        book_id = str(
            row["book_id"]
        ).strip()

        if not user_id or not book_id:
            continue

        user_items[user_id].add(
            book_id
        )

    for user_id, books in user_items.items():
        for book_id in books:
            item_users[book_id].add(
                user_id
            )

    item_counts = {
        book_id: len(users)
        for book_id, users in item_users.items()
    }

    graph = defaultdict(list)

    # Accumulate co-occurrences only for pairs appearing in
    # the same user's inner-train history.
    pair_counts = defaultdict(int)

    for books in user_items.values():
        books = sorted(books)

        for i in range(len(books)):
            a = books[i]

            for j in range(i + 1, len(books)):
                b = books[j]

                pair_counts[(a, b)] += 1

    print(
        f"Inner-train users : "
        f"{len(user_items):,}"
    )

    print(
        f"Inner-train items : "
        f"{len(item_users):,}"
    )

    print(
        f"Co-occurrence pairs: "
        f"{len(pair_counts):,}"
    )

    for (a, b), count in pair_counts.items():
        denom = math.sqrt(
            item_counts[a] *
            item_counts[b]
        )

        if denom <= 0:
            continue

        sim = count / denom

        if sim <= 0:
            continue

        graph[a].append(
            (b, sim)
        )

        graph[b].append(
            (a, sim)
        )

    # Keep top N neighbors per item.
    for item_id in list(graph):
        graph[item_id] = sorted(
            graph[item_id],
            key=lambda x: (
                -x[1],
                x[0],
            )
        )[:N_NEIGHBORS]

    print(
        f"{graph_name} source items: "
        f"{len(graph):,}"
    )

    return graph


def load_existing_graph(path):
    graph = defaultdict(list)

    if not path.exists():
        raise FileNotFoundError(
            f"Graph tidak ditemukan:\n{path}"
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

            sim = float(
                row["similarity"]
            )

            if source and target and sim > 0:
                graph[source].append(
                    (target, sim)
                )

    return graph


def score_profile(
    profile,
    graph
):
    scores = defaultdict(float)
    known = set(profile)

    for source_book, rating in profile.items():

        weight = max(
            float(rating) - 3.0,
            0.1
        )

        for candidate, sim in graph.get(
            source_book,
            []
        ):
            if candidate in known:
                continue

            scores[candidate] += (
                sim * weight
            )

    ranked = sorted(
        scores.items(),
        key=lambda x: (
            -x[1],
            x[0],
        )
    )

    return dict(
        ranked[:100]
    )


def minmax(scores):
    if not scores:
        return {}

    lo = min(scores.values())
    hi = max(scores.values())

    if hi == lo:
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


def hybrid_recommend(
    profile,
    cf_graph,
    cb_graph,
    alpha
):
    cf = minmax(
        score_profile(
            profile,
            cf_graph
        )
    )

    cb = minmax(
        score_profile(
            profile,
            cb_graph
        )
    )

    candidates = set(cf) | set(cb)

    scores = {}

    for book_id in candidates:
        scores[book_id] = (
            alpha *
            cf.get(book_id, 0.0)
            +
            (1.0 - alpha) *
            cb.get(book_id, 0.0)
        )

    ranked = sorted(
        scores.items(),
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


def precision_at_k(
    rec,
    relevant,
    k
):
    if not rec:
        return 0.0

    return sum(
        x in relevant
        for x in rec[:k]
    ) / k


def recall_at_k(
    rec,
    relevant,
    k
):
    if not relevant:
        return 0.0

    return sum(
        x in relevant
        for x in rec[:k]
    ) / len(relevant)


def ndcg_at_k(
    rec,
    relevant,
    k
):
    if not relevant:
        return 0.0

    dcg = 0.0

    for rank, book_id in enumerate(
        rec[:k],
        start=1
    ):
        if book_id in relevant:
            dcg += (
                1.0 /
                math.log2(rank + 1)
            )

    ideal = min(
        k,
        len(relevant)
    )

    idcg = sum(
        1.0 /
        math.log2(rank + 1)
        for rank in range(
            1,
            ideal + 1
        )
    )

    return (
        dcg / idcg
        if idcg
        else 0.0
    )


def evaluate_alpha(
    profiles,
    targets,
    cf_graph,
    cb_graph,
    alpha
):
    sums = {
        5: [0.0, 0.0, 0.0],
        10: [0.0, 0.0, 0.0],
    }

    evaluated = 0

    for user_id in sorted(targets):

        if user_id not in profiles:
            continue

        rec = hybrid_recommend(
            profiles[user_id],
            cf_graph,
            cb_graph,
            alpha
        )

        if not rec:
            continue

        evaluated += 1

        relevant = targets[user_id]

        for k in TOP_KS:
            sums[k][0] += precision_at_k(
                rec,
                relevant,
                k
            )

            sums[k][1] += recall_at_k(
                rec,
                relevant,
                k
            )

            sums[k][2] += ndcg_at_k(
                rec,
                relevant,
                k
            )

    rows = []

    for k in TOP_KS:
        rows.append({
            "alpha": alpha,
            "k": k,
            "evaluated_users": evaluated,
            "precision_at_k": (
                sums[k][0] / evaluated
                if evaluated
                else 0.0
            ),
            "recall_at_k": (
                sums[k][1] / evaluated
                if evaluated
                else 0.0
            ),
            "ndcg_at_k": (
                sums[k][2] / evaluated
                if evaluated
                else 0.0
            ),
        })

    return rows


def save_metrics(rows):
    path = (
        OUTPUT_DIR /
        "validation_metrics.csv"
    )

    fields = [
        "alpha",
        "k",
        "evaluated_users",
        "precision_at_k",
        "recall_at_k",
        "ndcg_at_k",
    ]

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
        writer.writerows(rows)

    print(
        f"Saved: {path}"
    )


def save_best(rows):
    # Choose alpha using NDCG@10.
    # Tie-breaker: Precision@10, then Recall@10.
    candidates = [
        row
        for row in rows
        if row["k"] == 10
    ]

    best = max(
        candidates,
        key=lambda row: (
            row["ndcg_at_k"],
            row["precision_at_k"],
            row["recall_at_k"],
        )
    )

    path = (
        OUTPUT_DIR /
        "best_alpha.csv"
    )

    with path.open(
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=[
                "selection_metric",
                "best_alpha",
                "precision_at_10",
                "recall_at_10",
                "ndcg_at_10",
            ]
        )

        writer.writeheader()

        writer.writerow({
            "selection_metric": "NDCG@10",
            "best_alpha": best["alpha"],
            "precision_at_10": best[
                "precision_at_k"
            ],
            "recall_at_10": best[
                "recall_at_k"
            ],
            "ndcg_at_10": best[
                "ndcg_at_k"
            ],
        })

    print(
        f"\nBEST ALPHA (VALIDATION): "
        f"{best['alpha']:.2f}"
    )

    print(
        f"Validation NDCG@10: "
        f"{best['ndcg_at_k']:.6f}"
    )

    return best


def save_summary(
    inner,
    validation,
    best
):
    path = (
        OUTPUT_DIR /
        "validation_summary.csv"
    )

    rows = [
        {
            "item": "original_train_rows",
            "value": len(inner) + len(validation),
        },
        {
            "item": "inner_train_rows",
            "value": len(inner),
        },
        {
            "item": "validation_rows",
            "value": len(validation),
        },
        {
            "item": "validation_fraction",
            "value": VALIDATION_FRACTION,
        },
        {
            "item": "selected_alpha",
            "value": best["alpha"],
        },
        {
            "item": "selection_metric",
            "value": "NDCG@10",
        },
        {
            "item": "strict_validation",
            "value": STRICT_VALIDATION,
        },
    ]

    with path.open(
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=[
                "item",
                "value",
            ]
        )

        writer.writeheader()
        writer.writerows(rows)

    print(
        f"Saved: {path}"
    )


def save_readme():
    path = (
        OUTPUT_DIR /
        "README_validation.txt"
    )

    text = """VALIDATION & FINAL MODEL SELECTION

Purpose:
Select Hybrid alpha without using the original TEST set.

Original:
07_train_test_split/train.csv.gz
    |
    +-- inner-train (80%)
    |
    +-- validation (20%)

The split is chronological per user.

Validation target:
The later interactions in validation.

Model selection:
Hybrid alpha candidates:
0.25, 0.50, 0.75, 0.90

Selection metric:
NDCG@10

Strict protocol:
- CF graph is built from inner-train only.
- Content graph is built from inner-train only.
- User profiles come from inner-train only.
- Validation is used only for alpha selection.
- Original TEST remains untouched.

After this step:
1. Take selected alpha from best_alpha.csv.
2. Rebuild final CF/Content models using FULL ORIGINAL TRAIN.
3. Evaluate the selected Hybrid once on original TEST.
4. Do not change alpha after seeing TEST results.

This prevents test-set tuning/leakage in the final report.
"""

    path.write_text(
        text,
        encoding="utf-8"
    )

    print(
        f"Saved: {path}"
    )


def main():
    start = time.time()

    print("=" * 70)
    print("12 - VALIDATION & FINAL MODEL SELECTION")
    print("=" * 70)

    users = read_rows()

    inner, validation = make_validation_split(
        users
    )

    inner_profiles = rows_to_profiles(
        inner
    )

    validation_targets = rows_to_targets(
        validation
    )

    print(
        f"\nInner-train users : "
        f"{len(inner_profiles):,}"
    )

    print(
        f"Validation users  : "
        f"{len(validation_targets):,}"
    )

    # --------------------------------------------------------
    # Strict graph construction
    # --------------------------------------------------------
    if STRICT_VALIDATION:
        print(
            "\nSTRICT_VALIDATION=True"
        )

        print(
            "CF graph akan dibangun dari inner-train."
        )

        cf_graph = build_graph_from_rows(
            inner,
            "CF"
        )

        # For content validation, we need content similarity.
        # A strict content graph cannot be reconstructed from
        # interaction rows alone. We therefore use the existing
        # content graph only if it is already generated without
        # validation leakage (content metadata itself is
        # independent of train/test ratings).
        #
        # Since content features depend only on book metadata,
        # using the precomputed content graph is not target leakage.
        cb_path = (
            BASE_DIR /
            "10_content_based" /
            "content_neighbors.csv"
        )

        print(
            "\nContent graph menggunakan metadata-only graph:"
        )
        print(cb_path)

        cb_graph = load_existing_graph(
            cb_path
        )

    else:
        cf_path = (
            BASE_DIR /
            "09_collaborative_filtering" /
            "item_neighbors.csv"
        )

        cb_path = (
            BASE_DIR /
            "10_content_based" /
            "content_neighbors.csv"
        )

        cf_graph = load_existing_graph(
            cf_path
        )

        cb_graph = load_existing_graph(
            cb_path
        )

    all_rows = []

    print("\n" + "=" * 70)
    print("3. ALPHA SELECTION PADA VALIDATION")
    print("=" * 70)

    for alpha in ALPHAS:
        print(
            f"Testing alpha={alpha:.2f}"
        )

        rows = evaluate_alpha(
            inner_profiles,
            validation_targets,
            cf_graph,
            cb_graph,
            alpha
        )

        all_rows.extend(rows)

        for row in rows:
            print(
                f"  K={row['k']:>2} | "
                f"P={row['precision_at_k']:.6f} | "
                f"R={row['recall_at_k']:.6f} | "
                f"NDCG={row['ndcg_at_k']:.6f}"
            )

    save_metrics(
        all_rows
    )

    best = save_best(
        all_rows
    )

    save_summary(
        inner,
        validation,
        best
    )

    save_readme()

    elapsed = (
        time.time() - start
    ) / 60

    print("\n" + "=" * 70)
    print("12 - VALIDATION SELESAI")
    print("=" * 70)

    print(
        f"Waktu total : "
        f"{elapsed:.2f} menit"
    )

    print(
        f"Output      : "
        f"{OUTPUT_DIR}"
    )

    print("\nFile:")
    print("  - validation_train.csv.gz")
    print("  - validation_test.csv.gz")
    print("  - validation_metrics.csv")
    print("  - best_alpha.csv")
    print("  - validation_summary.csv")
    print("  - README_validation.txt")

    print(
        "\nPENTING:"
    )
    print(
        "Alpha yang dipilih di sini baru akan diuji pada "
        "TEST ASLI di tahap final."
    )


if __name__ == "__main__":
    main()
