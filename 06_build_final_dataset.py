import gzip
import json
import csv
import random
import time
from pathlib import Path
from collections import Counter, defaultdict

# ============================================================
# Goodreads Fantasy & Paranormal
# FINAL DATASET CONSTRUCTION
# ============================================================
#
# Tujuan:
# Membuat dataset penelitian final secara reproducible.
#
# Keputusan berdasarkan EDA:
#   - Explicit rating: rating > 0
#   - Kandidat buku: candidate_novel = True
#   - Minimum rating per user: 10
#   - Minimum rating per book: 20
#   - Sampling user: 50,000
#   - Sampling: stratified berdasarkan jumlah rating user
#   - Random seed: 42
#   - Bahasa: TIDAK difilter
#
# Struktur project:
#
# novel-recommender/
# ├── eda_02_recommender/
# │   └── novel_candidate_books.csv
# ├── dataset_final/
# ├── 06_build_final_dataset.py
# └── goodreads_*.json.gz
#
# Output:
#   dataset_final/
#   ├── final_interactions.csv.gz
#   ├── final_books.csv
#   ├── sampled_users.csv
#   ├── final_dataset_summary.csv
#   └── README_dataset.txt
#
# Catatan:
# Script melakukan beberapa pass terhadap interactions karena
# kita ingin sampling user secara benar setelah filtering book.
# File .gz asli TIDAK diubah.
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

INPUT_DIR = BASE_DIR / "eda_02_recommender"
OUTPUT_DIR = BASE_DIR / "dataset_final"
OUTPUT_DIR.mkdir(exist_ok=True)

INTERACTIONS_FILE = BASE_DIR / "goodreads_interactions_fantasy_paranormal.json.gz"
BOOKS_FILE = BASE_DIR / "goodreads_books_fantasy_paranormal.json.gz"
CANDIDATE_FILE = INPUT_DIR / "novel_candidate_books.csv"

# ------------------------------------------------------------
# Research parameters
# ------------------------------------------------------------

MIN_USER_RATINGS = 10
MIN_BOOK_RATINGS = 20

SAMPLE_SIZE = 50_000
RANDOM_SEED = 42

# Stratification bins.
# User dengan 10-20 rating, 21-50, 51-100, >100.
STRATA = [
    ("10-20", 10, 20),
    ("21-50", 21, 50),
    ("51-100", 51, 100),
    (">100", 101, float("inf")),
]


def safe_int(value):
    try:
        if value is None or str(value).strip() == "":
            return 0
        return int(float(value))
    except (ValueError, TypeError):
        return 0


def load_candidate_books():
    print("\n" + "=" * 70)
    print("1. MEMBACA KANDIDAT NOVEL")
    print("=" * 70)

    if not CANDIDATE_FILE.exists():
        raise FileNotFoundError(
            f"File tidak ditemukan:\n{CANDIDATE_FILE}"
        )

    candidate_books = set()

    with CANDIDATE_FILE.open(
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as f:
        reader = csv.DictReader(f)

        for row in reader:
            is_candidate = str(
                row.get("candidate_novel", "")
            ).strip().lower()

            if is_candidate == "true":
                book_id = str(
                    row.get("book_id", "")
                ).strip()

                if book_id:
                    candidate_books.add(book_id)

    print(f"Kandidat novel: {len(candidate_books):,}")

    return candidate_books


def count_all_explicit_ratings(candidate_books):
    """
    Pass 1:
    Menghitung jumlah explicit rating per user dan per candidate book.
    """

    print("\n" + "=" * 70)
    print("2. PASS 1 - USER & BOOK RATING COUNTS")
    print("=" * 70)

    user_counts = Counter()
    book_counts = Counter()

    explicit_total = 0
    candidate_total = 0

    start = time.time()

    with gzip.open(
        INTERACTIONS_FILE,
        "rt",
        encoding="utf-8"
    ) as f:

        for i, line in enumerate(f, 1):
            line = line.strip()

            if not line:
                continue

            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue

            rating = safe_int(row.get("rating", 0))

            if rating <= 0:
                continue

            explicit_total += 1

            user_id = str(row.get("user_id", "")).strip()
            book_id = str(row.get("book_id", "")).strip()

            if not user_id or not book_id:
                continue

            if book_id in candidate_books:
                candidate_total += 1
                user_counts[user_id] += 1
                book_counts[book_id] += 1

            if i % 2_000_000 == 0:
                elapsed = (time.time() - start) / 60
                print(
                    f"  {i:,} rows | "
                    f"candidate ratings={candidate_total:,} | "
                    f"{elapsed:.1f} menit"
                )

    print("\nHASIL PASS 1:")
    print(f"Explicit ratings seluruh dataset : {explicit_total:,}")
    print(f"Candidate explicit ratings       : {candidate_total:,}")
    print(f"Candidate users                  : {len(user_counts):,}")
    print(f"Candidate books                  : {len(book_counts):,}")

    return user_counts, book_counts


def select_eligible_entities(user_counts, book_counts):
    """
    User >= 10 dan book >= 20.
    """

    eligible_users = {
        user_id
        for user_id, count in user_counts.items()
        if count >= MIN_USER_RATINGS
    }

    eligible_books = {
        book_id
        for book_id, count in book_counts.items()
        if count >= MIN_BOOK_RATINGS
    }

    print("\n" + "=" * 70)
    print("3. FILTER THRESHOLD")
    print("=" * 70)

    print(
        f"User >= {MIN_USER_RATINGS}: "
        f"{len(eligible_users):,}"
    )

    print(
        f"Book >= {MIN_BOOK_RATINGS}: "
        f"{len(eligible_books):,}"
    )

    return eligible_users, eligible_books


def count_final_user_degrees(eligible_users, eligible_books):
    """
    Pass 2:
    Setelah user dan book threshold diketahui, hitung degree user
    pada graph final.

    Ini dipakai untuk stratified sampling yang benar.
    """

    print("\n" + "=" * 70)
    print("4. PASS 2 - FINAL USER DEGREE")
    print("=" * 70)

    final_user_counts = Counter()
    final_book_counts = Counter()

    final_interactions = 0

    start = time.time()

    with gzip.open(
        INTERACTIONS_FILE,
        "rt",
        encoding="utf-8"
    ) as f:

        for i, line in enumerate(f, 1):
            line = line.strip()

            if not line:
                continue

            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue

            rating = safe_int(row.get("rating", 0))

            if rating <= 0:
                continue

            user_id = str(row.get("user_id", "")).strip()
            book_id = str(row.get("book_id", "")).strip()

            if (
                user_id in eligible_users
                and book_id in eligible_books
            ):
                final_interactions += 1
                final_user_counts[user_id] += 1
                final_book_counts[book_id] += 1

            if i % 2_000_000 == 0:
                elapsed = (time.time() - start) / 60
                print(
                    f"  {i:,} rows | "
                    f"final interactions={final_interactions:,} | "
                    f"{elapsed:.1f} menit"
                )

    print("\nFINAL GRAPH SEBELUM SAMPLING:")
    print(f"Users       : {len(final_user_counts):,}")
    print(f"Books       : {len(final_book_counts):,}")
    print(f"Interactions: {final_interactions:,}")

    return final_user_counts, final_book_counts, final_interactions


def get_stratum(count):
    for name, low, high in STRATA:
        if low <= count <= high:
            return name
    return None


def stratified_sample_users(final_user_counts):
    """
    Stratified sampling dengan proporsi jumlah user pada tiap strata.
    Random seed tetap agar hasil dapat direproduksi.
    """

    print("\n" + "=" * 70)
    print("5. STRATIFIED SAMPLING 50.000 USER")
    print("=" * 70)

    rng = random.Random(RANDOM_SEED)

    strata_users = defaultdict(list)

    for user_id, count in final_user_counts.items():
        stratum = get_stratum(count)

        if stratum:
            strata_users[stratum].append(user_id)

    total_eligible = len(final_user_counts)

    # Hitung target proporsional.
    raw_targets = {}
    base_targets = {}
    remainders = []

    for name, _, _ in STRATA:
        available = len(strata_users[name])

        if total_eligible:
            raw = SAMPLE_SIZE * available / total_eligible
        else:
            raw = 0

        base = min(available, int(raw))

        raw_targets[name] = raw
        base_targets[name] = base

        remainders.append(
            (raw - int(raw), name)
        )

    # Distribusikan sisa sample berdasarkan remainder terbesar.
    current_total = sum(base_targets.values())
    remaining = min(
        SAMPLE_SIZE - current_total,
        total_eligible - current_total
    )

    remainders.sort(reverse=True)

    for _, name in remainders:
        if remaining <= 0:
            break

        if base_targets[name] < len(strata_users[name]):
            base_targets[name] += 1
            remaining -= 1

    sampled_users = []

    rows = []

    for name, low, high in STRATA:
        users = strata_users[name]
        target = base_targets[name]

        if target > 0:
            selected = rng.sample(
                users,
                min(target, len(users))
            )
        else:
            selected = []

        sampled_users.extend(selected)

        rows.append({
            "stratum": name,
            "rating_range": (
                f"{low}-{high}"
                if high != float("inf")
                else f"{low}+"
            ),
            "available_users": len(users),
            "target_sample": target,
            "actual_sample": len(selected),
            "percentage_of_available": (
                len(selected) / len(users) * 100
                if users else 0
            ),
        })

    # Safety check.
    if len(sampled_users) < SAMPLE_SIZE:
        remaining_users = [
            u for u in final_user_counts
            if u not in set(sampled_users)
        ]

        extra_needed = min(
            SAMPLE_SIZE - len(sampled_users),
            len(remaining_users)
        )

        sampled_users.extend(
            rng.sample(
                remaining_users,
                extra_needed
            )
        )

    # Jika somehow lebih, trim reproducibly.
    if len(sampled_users) > SAMPLE_SIZE:
        sampled_users = rng.sample(
            sampled_users,
            SAMPLE_SIZE
        )

    print(f"Total eligible users : {total_eligible:,}")
    print(f"Target sample        : {SAMPLE_SIZE:,}")
    print(f"Actual sample        : {len(sampled_users):,}")

    print("\nDISTRIBUSI SAMPLE:")
    for row in rows:
        print(
            f"  {row['stratum']:>7s} | "
            f"available={row['available_users']:>8,} | "
            f"sample={row['actual_sample']:>7,}"
        )

    return sampled_users, rows


def extract_final_interactions(
    sampled_users,
    eligible_books
):
    """
    Pass 3:
    Ambil seluruh explicit interactions milik sampled users
    terhadap eligible books.
    """

    print("\n" + "=" * 70)
    print("6. PASS 3 - EKSTRAK DATASET FINAL")
    print("=" * 70)

    sampled_user_set = set(sampled_users)

    output_path = OUTPUT_DIR / "final_interactions.csv.gz"

    columns = [
        "user_id",
        "book_id",
        "rating",
        "is_read",
        "date_added",
        "date_updated",
    ]

    user_counts = Counter()
    book_counts = Counter()

    rating_counts = Counter()

    total_rows = 0
    start = time.time()

    with gzip.open(
        INTERACTIONS_FILE,
        "rt",
        encoding="utf-8"
    ) as source, gzip.open(
        output_path,
        "wt",
        encoding="utf-8",
        newline=""
    ) as target:

        writer = csv.DictWriter(
            target,
            fieldnames=columns
        )

        writer.writeheader()

        for i, line in enumerate(source, 1):
            line = line.strip()

            if not line:
                continue

            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue

            rating = safe_int(row.get("rating", 0))

            if rating <= 0:
                continue

            user_id = str(row.get("user_id", "")).strip()
            book_id = str(row.get("book_id", "")).strip()

            if (
                user_id in sampled_user_set
                and book_id in eligible_books
            ):
                output_row = {
                    "user_id": user_id,
                    "book_id": book_id,
                    "rating": rating,
                    "is_read": row.get("is_read", ""),
                    "date_added": row.get("date_added", ""),
                    "date_updated": row.get("date_updated", ""),
                }

                writer.writerow(output_row)

                total_rows += 1
                user_counts[user_id] += 1
                book_counts[book_id] += 1
                rating_counts[rating] += 1

            if i % 2_000_000 == 0:
                elapsed = (time.time() - start) / 60
                print(
                    f"  {i:,} rows | "
                    f"written={total_rows:,} | "
                    f"{elapsed:.1f} menit"
                )

    print("\nDATASET INTERACTION SELESAI:")
    print(f"Rows       : {total_rows:,}")
    print(f"Users      : {len(user_counts):,}")
    print(f"Books      : {len(book_counts):,}")
    print(f"Output     : {output_path}")

    return (
        output_path,
        user_counts,
        book_counts,
        rating_counts,
        total_rows
    )


def export_sampled_users(
    sampled_users,
    final_user_counts,
    final_sample_counts
):
    path = OUTPUT_DIR / "sampled_users.csv"

    rows = []

    for user_id in sampled_users:
        original_degree = final_user_counts.get(user_id, 0)
        sample_degree = final_sample_counts.get(user_id, 0)

        rows.append({
            "user_id": user_id,
            "final_graph_rating_count": original_degree,
            "sample_dataset_rating_count": sample_degree,
            "stratum": get_stratum(original_degree),
        })

    rows.sort(
        key=lambda x: (
            x["stratum"],
            x["user_id"]
        )
    )

    with path.open(
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=rows[0].keys()
        )

        writer.writeheader()
        writer.writerows(rows)

    print(f"Saved: {path}")


def load_book_metadata(selected_book_ids):
    """
    Membaca metadata buku asli dan menyimpan hanya buku yang
    muncul dalam final interaction dataset.
    """

    print("\n" + "=" * 70)
    print("7. MENGAMBIL BOOK METADATA")
    print("=" * 70)

    output_path = OUTPUT_DIR / "final_books.csv"

    columns = [
        "book_id",
        "title",
        "title_without_series",
        "authors",
        "description",
        "language_code",
        "average_rating",
        "ratings_count",
        "text_reviews_count",
        "publication_year",
        "popular_shelves",
        "num_pages",
        "is_ebook",
        "publisher",
        "series",
    ]

    found = 0

    with gzip.open(
        BOOKS_FILE,
        "rt",
        encoding="utf-8"
    ) as source, output_path.open(
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as target:

        writer = csv.DictWriter(
            target,
            fieldnames=columns
        )

        writer.writeheader()

        for line in source:
            line = line.strip()

            if not line:
                continue

            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue

            book_id = str(
                row.get("book_id", "")
            ).strip()

            if book_id not in selected_book_ids:
                continue

            authors = row.get("authors", [])
            shelves = row.get("popular_shelves", [])

            # Simpan list/dict sebagai JSON string agar CSV tetap valid.
            writer.writerow({
                "book_id": book_id,
                "title": row.get("title", ""),
                "title_without_series": row.get(
                    "title_without_series", ""
                ),
                "authors": json.dumps(
                    authors,
                    ensure_ascii=False
                ),
                "description": row.get("description", ""),
                "language_code": row.get(
                    "language_code", ""
                ),
                "average_rating": row.get(
                    "average_rating", ""
                ),
                "ratings_count": row.get(
                    "ratings_count", ""
                ),
                "text_reviews_count": row.get(
                    "text_reviews_count", ""
                ),
                "publication_year": row.get(
                    "publication_year", ""
                ),
                "popular_shelves": json.dumps(
                    shelves,
                    ensure_ascii=False
                ),
                "num_pages": row.get(
                    "num_pages", ""
                ),
                "is_ebook": row.get(
                    "is_ebook", ""
                ),
                "publisher": row.get(
                    "publisher", ""
                ),
                "series": row.get(
                    "series", ""
                ),
            })

            found += 1

    print(f"Book metadata ditemukan: {found:,}")
    print(f"Output: {output_path}")

    return output_path


def save_summary(
    final_interactions,
    final_users,
    final_books,
    rating_counts,
    sampling_rows
):
    path = OUTPUT_DIR / "final_dataset_summary.csv"

    possible = final_users * final_books

    density = (
        final_interactions / possible
        if possible
        else 0
    )

    rows = [
        {
            "metric": "min_user_ratings",
            "value": MIN_USER_RATINGS
        },
        {
            "metric": "min_book_ratings",
            "value": MIN_BOOK_RATINGS
        },
        {
            "metric": "sample_size_target",
            "value": SAMPLE_SIZE
        },
        {
            "metric": "random_seed",
            "value": RANDOM_SEED
        },
        {
            "metric": "final_users",
            "value": final_users
        },
        {
            "metric": "final_books",
            "value": final_books
        },
        {
            "metric": "final_interactions",
            "value": final_interactions
        },
        {
            "metric": "possible_user_book_pairs",
            "value": possible
        },
        {
            "metric": "density_percent",
            "value": density * 100
        },
        {
            "metric": "sparsity_percent",
            "value": (1 - density) * 100
        },
    ]

    for rating in sorted(rating_counts):
        rows.append({
            "metric": f"rating_{rating}_count",
            "value": rating_counts[rating]
        })

    with path.open(
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=["metric", "value"]
        )

        writer.writeheader()
        writer.writerows(rows)

    sampling_path = OUTPUT_DIR / "sampling_distribution.csv"

    with sampling_path.open(
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as f:

        if sampling_rows:
            writer = csv.DictWriter(
                f,
                fieldnames=sampling_rows[0].keys()
            )
            writer.writeheader()
            writer.writerows(sampling_rows)

    print(f"Saved: {path}")
    print(f"Saved: {sampling_path}")


def save_readme():
    path = OUTPUT_DIR / "README_dataset.txt"

    text = f"""GOODREADS FANTASY & PARANORMAL - FINAL RESEARCH DATASET

Dataset dibuat secara reproducible menggunakan:
- Explicit rating: rating > 0
- Candidate novel: candidate_novel = True
- Minimum ratings per user: {MIN_USER_RATINGS}
- Minimum ratings per book: {MIN_BOOK_RATINGS}
- User sampling: {SAMPLE_SIZE:,}
- Sampling method: stratified sampling berdasarkan jumlah rating
- Random seed: {RANDOM_SEED}
- Language filter: NONE

Strata:
- 10-20 ratings
- 21-50 ratings
- 51-100 ratings
- >100 ratings

Files:
- final_interactions.csv.gz
  Explicit user-book ratings yang digunakan untuk recommender system.

- final_books.csv
  Metadata buku yang muncul pada final interaction dataset.

- sampled_users.csv
  Daftar user yang dipilih dan informasi stratanya.

- final_dataset_summary.csv
  Ringkasan ukuran dataset dan distribusi rating.

- sampling_distribution.csv
  Distribusi stratified sampling.

Catatan:
Dataset ini adalah candidate final dataset untuk penelitian.
Train/test split dan simulasi cold-start BELUM dilakukan pada tahap ini.

Untuk eksperimen cold-start, known ratings 1, 3, dan 5
akan ditentukan pada tahap evaluasi/modeling, bukan dengan
mengubah dataset mentah ini.
"""

    path.write_text(text, encoding="utf-8")
    print(f"Saved: {path}")


def main():
    print("=" * 70)
    print("GOODREADS - FINAL DATASET CONSTRUCTION")
    print("=" * 70)

    required_files = [
        INTERACTIONS_FILE,
        BOOKS_FILE,
        CANDIDATE_FILE,
    ]

    for file in required_files:
        if not file.exists():
            print(f"\nERROR: file tidak ditemukan:\n{file}")
            input("\nTekan Enter untuk keluar...")
            return

    overall_start = time.time()

    # 1
    candidate_books = load_candidate_books()

    # 2
    user_counts, book_counts = count_all_explicit_ratings(
        candidate_books
    )

    # 3
    eligible_users, eligible_books = select_eligible_entities(
        user_counts,
        book_counts
    )

    # 4
    final_user_counts, final_book_counts, _ = count_final_user_degrees(
        eligible_users,
        eligible_books
    )

    # 5
    sampled_users, sampling_rows = stratified_sample_users(
        final_user_counts
    )

    # 6
    (
        interactions_path,
        sampled_user_counts,
        sampled_book_counts,
        rating_counts,
        final_interactions
    ) = extract_final_interactions(
        sampled_users,
        eligible_books
    )

    # 7
    selected_book_ids = set(sampled_book_counts.keys())

    books_path = load_book_metadata(
        selected_book_ids
    )

    # 8
    export_sampled_users(
        sampled_users,
        final_user_counts,
        sampled_user_counts
    )

    # 9
    save_summary(
        final_interactions,
        len(sampled_user_counts),
        len(sampled_book_counts),
        rating_counts,
        sampling_rows
    )

    # 10
    save_readme()

    elapsed = (time.time() - overall_start) / 60

    print("\n" + "=" * 70)
    print("FINAL DATASET CONSTRUCTION SELESAI")
    print("=" * 70)

    print(f"Waktu total             : {elapsed:.1f} menit")
    print(f"Final users             : {len(sampled_user_counts):,}")
    print(f"Final books             : {len(sampled_book_counts):,}")
    print(f"Final interactions      : {final_interactions:,}")
    print(f"Output folder           : {OUTPUT_DIR}")

    print("\nFile utama:")
    print("  1. final_interactions.csv.gz")
    print("  2. final_books.csv")
    print("  3. sampled_users.csv")
    print("  4. final_dataset_summary.csv")
    print("  5. sampling_distribution.csv")
    print("  6. README_dataset.txt")

    print("\nDataset siap untuk tahap:")
    print("  Train/Test Split")
    print("  Baseline")
    print("  Collaborative Filtering")
    print("  Content-Based Filtering")
    print("  Hybrid Recommendation")
    print("  Cold-Start Evaluation")


if __name__ == "__main__":
    main()
