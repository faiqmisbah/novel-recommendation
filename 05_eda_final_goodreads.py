import gzip
import json
import csv
import time
from pathlib import Path
from collections import Counter

# ============================================================
# Goodreads Fantasy & Paranormal
# EDA Tahap 5 - Final Dataset & Cold-Start Feasibility
# ============================================================
#
# Tujuan:
# 1. Mengevaluasi kandidat threshold:
#       User >= 10 explicit ratings
#       Book >= 20 explicit ratings
# 2. Melihat distribusi jumlah rating per user/book
# 3. Menghitung jumlah interaction yang benar-benar masuk
# 4. Melihat kelayakan sampling 50K / 100K users
# 5. Mengecek apakah simulasi cold-start 1, 3, dan 5 known ratings
#    memungkinkan
#
# Struktur project:
# novel-recommender/
# ├── eda_02_recommender/
# │   └── novel_candidate_books.csv
# ├── eda_05_final/
# ├── 05_eda_final_goodreads.py
# └── goodreads_interactions_fantasy_paranormal.json.gz
#
# File asli TIDAK diubah.
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

INPUT_DIR = BASE_DIR / "eda_02_recommender"
OUTPUT_DIR = BASE_DIR / "eda_05_final"
OUTPUT_DIR.mkdir(exist_ok=True)

INTERACTIONS_FILE = BASE_DIR / "goodreads_interactions_fantasy_paranormal.json.gz"
CANDIDATE_FILE = INPUT_DIR / "novel_candidate_books.csv"

# Kandidat utama dari hasil EDA Tahap 4
MIN_USER_RATINGS = 10
MIN_BOOK_RATINGS = 20

# Ukuran sampling yang ingin kita evaluasi
SAMPLE_SIZES = [25_000, 50_000, 100_000]

# Known interactions untuk simulasi cold-start
COLD_START_LEVELS = [1, 3, 5]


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
            if str(row.get("candidate_novel", "")).lower() == "true":
                book_id = str(row.get("book_id", "")).strip()

                if book_id:
                    candidate_books.add(book_id)

    print(f"Kandidat novel: {len(candidate_books):,}")

    return candidate_books


def first_pass_counts(candidate_books):
    print("\n" + "=" * 70)
    print("2. PASS 1 - MENGHITUNG RATING USER & NOVEL")
    print("=" * 70)

    user_counts = Counter()
    book_counts = Counter()

    total_explicit = 0
    candidate_explicit = 0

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

            total_explicit += 1

            user_id = str(row.get("user_id", "")).strip()
            book_id = str(row.get("book_id", "")).strip()

            if user_id:
                user_counts[user_id] += 1

            if book_id:
                book_counts[book_id] += 1

            if book_id in candidate_books:
                candidate_explicit += 1

            if i % 2_000_000 == 0:
                elapsed = time.time() - start
                print(
                    f"  {i:,} rows | "
                    f"explicit={total_explicit:,} | "
                    f"{elapsed / 60:.1f} menit"
                )

    print("\nHASIL PASS 1:")
    print(f"Explicit ratings       : {total_explicit:,}")
    print(f"Candidate ratings      : {candidate_explicit:,}")
    print(f"Unique users           : {len(user_counts):,}")
    print(f"Unique books           : {len(book_counts):,}")

    return user_counts, book_counts


def summarize_distribution(counter, thresholds):
    values = list(counter.values())

    if not values:
        return {}

    values.sort()

    def percentile(p):
        index = int(round((len(values) - 1) * p))
        return values[index]

    result = {
        "min": min(values),
        "median": percentile(0.50),
        "p75": percentile(0.75),
        "p90": percentile(0.90),
        "p95": percentile(0.95),
        "p99": percentile(0.99),
        "max": max(values),
    }

    for threshold in thresholds:
        result[f"ge_{threshold}"] = sum(
            v >= threshold for v in values
        )

    return result


def print_distributions(user_counts, book_counts):
    print("\n" + "=" * 70)
    print("3. DISTRIBUSI USER & NOVEL")
    print("=" * 70)

    print("\nUSER - JUMLAH EXPLICIT RATING:")
    u = summarize_distribution(
        user_counts,
        [1, 3, 5, 10, 20, 50, 100]
    )

    for key, value in u.items():
        print(f"  {key:12s}: {value:,}")

    print("\nNOVEL - JUMLAH EXPLICIT RATING:")
    b = summarize_distribution(
        book_counts,
        [1, 5, 10, 20, 50, 100, 500]
    )

    for key, value in b.items():
        print(f"  {key:12s}: {value:,}")

    return u, b


def second_pass_final_edges(
    candidate_books,
    user_counts,
    book_counts
):
    print("\n" + "=" * 70)
    print("4. PASS 2 - MEMBENTUK EDGE DATASET FINAL")
    print("=" * 70)

    eligible_users = {
        user_id
        for user_id, count in user_counts.items()
        if count >= MIN_USER_RATINGS
    }

    eligible_books = {
        book_id
        for book_id, count in book_counts.items()
        if (
            count >= MIN_BOOK_RATINGS
            and book_id in candidate_books
        )
    }

    print(f"Eligible users : {len(eligible_users):,}")
    print(f"Eligible novels: {len(eligible_books):,}")

    # Statistik degree user dan book setelah filtering.
    final_user_counts = Counter()
    final_book_counts = Counter()

    # Untuk cold-start, kita perlu mengetahui user mana yang punya
    # minimal jumlah interaction yang cukup untuk simulasi.
    #
    # Kita tidak menyimpan seluruh interaction ke memory.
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
                elapsed = time.time() - start
                print(
                    f"  Pass 2: {i:,} rows | "
                    f"final interactions={final_interactions:,} | "
                    f"{elapsed / 60:.1f} menit"
                )

    print("\nDATASET FINAL CANDIDATE:")
    print(f"Users       : {len(final_user_counts):,}")
    print(f"Novels      : {len(final_book_counts):,}")
    print(f"Interactions: {final_interactions:,}")

    possible = len(final_user_counts) * len(final_book_counts)

    density = (
        final_interactions / possible
        if possible
        else 0
    )

    sparsity = 1 - density

    print(f"Density     : {density * 100:.6f}%")
    print(f"Sparsity    : {sparsity * 100:.6f}%")

    return (
        eligible_users,
        eligible_books,
        final_user_counts,
        final_book_counts,
        final_interactions
    )


def cold_start_feasibility(final_user_counts):
    print("\n" + "=" * 70)
    print("5. KELAYAKAN SIMULASI COLD-START")
    print("=" * 70)

    rows = []

    for level in COLD_START_LEVELS:
        eligible = sum(
            count >= level + 1
            for count in final_user_counts.values()
        )

        rows.append({
            "known_ratings": level,
            "minimum_total_ratings_needed": level + 1,
            "eligible_users": eligible,
            "percentage_of_final_users": (
                eligible / len(final_user_counts) * 100
                if final_user_counts else 0
            ),
        })

        print(
            f"Known ratings = {level}: "
            f"{eligible:,} users "
            f"({rows[-1]['percentage_of_final_users']:.2f}%)"
        )

    return rows


def sampling_analysis(final_user_counts, final_book_counts):
    print("\n" + "=" * 70)
    print("6. ANALISIS UKURAN SAMPLING")
    print("=" * 70)

    rows = []

    total_users = len(final_user_counts)
    total_books = len(final_book_counts)

    for sample_size in SAMPLE_SIZES:
        if sample_size > total_users:
            continue

        percentage = sample_size / total_users * 100

        rows.append({
            "sample_users": sample_size,
            "available_final_users": total_users,
            "percentage_of_final_users": percentage,
            "available_final_books": total_books,
        })

        print(
            f"Sample {sample_size:,} users = "
            f"{percentage:.2f}% dari eligible users"
        )

    return rows


def save_csv(filename, rows):
    if not rows:
        return

    path = OUTPUT_DIR / filename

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


def save_final_summary(
    final_user_counts,
    final_book_counts,
    final_interactions
):
    possible = len(final_user_counts) * len(final_book_counts)

    density = (
        final_interactions / possible
        if possible
        else 0
    )

    rows = [{
        "min_user_ratings": MIN_USER_RATINGS,
        "min_book_ratings": MIN_BOOK_RATINGS,
        "final_users": len(final_user_counts),
        "final_books": len(final_book_counts),
        "final_interactions": final_interactions,
        "possible_user_book_pairs": possible,
        "density": density,
        "density_percent": density * 100,
        "sparsity": 1 - density,
        "sparsity_percent": (1 - density) * 100,
    }]

    save_csv("final_dataset_summary.csv", rows)


def main():
    print("=" * 70)
    print("GOODREADS FANTASY & PARANORMAL - EDA TAHAP 5")
    print("FINAL DATASET & COLD-START FEASIBILITY")
    print("=" * 70)

    if not INTERACTIONS_FILE.exists():
        print("\nERROR: interactions file tidak ditemukan:")
        print(INTERACTIONS_FILE)
        input("\nTekan Enter untuk keluar...")
        return

    if not CANDIDATE_FILE.exists():
        print("\nERROR: candidate file tidak ditemukan:")
        print(CANDIDATE_FILE)
        input("\nTekan Enter untuk keluar...")
        return

    overall_start = time.time()

    candidate_books = load_candidate_books()

    user_counts, book_counts = first_pass_counts(
        candidate_books
    )

    user_distribution, book_distribution = print_distributions(
        user_counts,
        book_counts
    )

    (
        eligible_users,
        eligible_books,
        final_user_counts,
        final_book_counts,
        final_interactions
    ) = second_pass_final_edges(
        candidate_books,
        user_counts,
        book_counts
    )

    cold_rows = cold_start_feasibility(
        final_user_counts
    )

    sample_rows = sampling_analysis(
        final_user_counts,
        final_book_counts
    )

    save_final_summary(
        final_user_counts,
        final_book_counts,
        final_interactions
    )

    save_csv(
        "cold_start_feasibility.csv",
        cold_rows
    )

    save_csv(
        "sampling_analysis.csv",
        sample_rows
    )

    print("\n" + "=" * 70)
    print("7. DISTRIBUSI FINAL USER")
    print("=" * 70)

    final_user_distribution = summarize_distribution(
        final_user_counts,
        [1, 3, 5, 10, 20, 50, 100]
    )

    for key, value in final_user_distribution.items():
        print(f"  {key:12s}: {value:,}")

    print("\n" + "=" * 70)
    print("8. DISTRIBUSI FINAL NOVEL")
    print("=" * 70)

    final_book_distribution = summarize_distribution(
        final_book_counts,
        [1, 5, 10, 20, 50, 100, 500]
    )

    for key, value in final_book_distribution.items():
        print(f"  {key:12s}: {value:,}")

    print("\n" + "=" * 70)
    print("EDA TAHAP 5 SELESAI")
    print("=" * 70)

    elapsed = (time.time() - overall_start) / 60
    print(f"Total waktu: {elapsed:.1f} menit")
    print(f"Output folder: {OUTPUT_DIR}")

    print("\nFile penting:")
    print("  - final_dataset_summary.csv")
    print("  - cold_start_feasibility.csv")
    print("  - sampling_analysis.csv")

    print("\nKirimkan ketiga file tersebut kepada saya.")
    print("Setelah itu kita akan LOCK dataset final dan")
    print("mulai preprocessing/modeling.")


if __name__ == "__main__":
    main()
