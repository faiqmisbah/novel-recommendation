import csv
import gzip
from collections import Counter
from pathlib import Path

# ============================================================
# 06c - CORRECT FINAL DATASET
# ============================================================
# Memperbaiki hasil 06_build_final_dataset.py.
#
# Temuan:
# Setelah filter book >= 20 diterapkan, 20 user yang sebelumnya
# eligible ternyata hanya memiliki <10 interaction pada graph
# final. Script lama memasukkan 20 user tersebut sebagai fallback.
#
# Akibatnya:
#   - 50,000 users tercatat
#   - tetapi 20 user memiliki hanya 5-9 ratings
#
# Perbaikan:
#   - pertahankan hanya user dengan >=10 final interactions
#   - hasil final menjadi 49,980 users
#   - tidak perlu membaca 55 juta baris dataset asli lagi
#   - gunakan final_interactions.csv.gz yang sudah tersedia
#
# Output koreksi:
#   dataset_final/
#   ├── final_interactions_corrected.csv.gz
#   ├── final_books_corrected.csv
#   ├── sampled_users_corrected.csv
#   ├── final_dataset_summary_corrected.csv
#   └── sampling_distribution_corrected.csv
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "dataset_final"

INTERACTIONS_FILE = DATASET_DIR / "final_interactions.csv.gz"
BOOKS_FILE = DATASET_DIR / "final_books.csv"

MIN_USER_RATINGS = 10
MIN_BOOK_RATINGS = 20


def get_stratum(n):
    if 10 <= n <= 20:
        return "10-20"
    if 21 <= n <= 50:
        return "21-50"
    if 51 <= n <= 100:
        return "51-100"
    if n > 100:
        return ">100"
    return None


def main():
    if not INTERACTIONS_FILE.exists():
        raise FileNotFoundError(INTERACTIONS_FILE)

    if not BOOKS_FILE.exists():
        raise FileNotFoundError(BOOKS_FILE)

    print("=" * 70)
    print("06c - CORRECTION FINAL DATASET")
    print("=" * 70)

    # --------------------------------------------------------
    # PASS 1: hitung degree user pada dataset final saat ini
    # --------------------------------------------------------
    print("\n1. Mengecek user pada final_interactions.csv.gz...")

    user_counts = Counter()

    with gzip.open(INTERACTIONS_FILE, "rt", encoding="utf-8") as f:
        reader = csv.DictReader(f)

        for row in reader:
            user_counts[row["user_id"]] += 1

    valid_users = {
        user_id
        for user_id, n in user_counts.items()
        if n >= MIN_USER_RATINGS
    }

    removed_users = {
        user_id
        for user_id, n in user_counts.items()
        if n < MIN_USER_RATINGS
    }

    print(f"User awal     : {len(user_counts):,}")
    print(f"User valid    : {len(valid_users):,}")
    print(f"User dihapus  : {len(removed_users):,}")

    if removed_users:
        print("\nUser yang dihapus karena <10 ratings:")
        for user_id in sorted(removed_users):
            print(
                f"  {user_id}: "
                f"{user_counts[user_id]} ratings"
            )

    # --------------------------------------------------------
    # PASS 2: tulis interaction yang sudah dikoreksi
    # --------------------------------------------------------
    print("\n2. Membuat final_interactions_corrected.csv.gz...")

    corrected_interactions = DATASET_DIR / "final_interactions_corrected.csv.gz"

    book_counts = Counter()
    rating_counts = Counter()
    corrected_rows = 0

    with gzip.open(INTERACTIONS_FILE, "rt", encoding="utf-8") as source, \
         gzip.open(corrected_interactions, "wt", encoding="utf-8", newline="") as target:

        reader = csv.DictReader(source)

        fieldnames = reader.fieldnames

        writer = csv.DictWriter(
            target,
            fieldnames=fieldnames
        )
        writer.writeheader()

        for row in reader:
            user_id = row["user_id"]

            if user_id not in valid_users:
                continue

            writer.writerow(row)

            book_counts[row["book_id"]] += 1
            rating_counts[int(row["rating"])] += 1
            corrected_rows += 1

    print(f"Corrected interactions : {corrected_rows:,}")
    print(f"Corrected books        : {len(book_counts):,}")

    # --------------------------------------------------------
    # PASS 3: koreksi metadata buku
    # --------------------------------------------------------
    print("\n3. Membuat final_books_corrected.csv...")

    corrected_books = DATASET_DIR / "final_books_corrected.csv"

    with BOOKS_FILE.open(
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as source, corrected_books.open(
        "w",
        encoding="utf-8",
        newline=""
    ) as target:

        reader = csv.DictReader(source)
        writer = csv.DictWriter(
            target,
            fieldnames=reader.fieldnames
        )
        writer.writeheader()

        for row in reader:
            if row["book_id"] in book_counts:
                writer.writerow(row)

    print(f"Corrected book metadata: {len(book_counts):,}")

    # --------------------------------------------------------
    # PASS 4: sampled_users corrected
    # --------------------------------------------------------
    print("\n4. Membuat sampled_users_corrected.csv...")

    sampled_users = DATASET_DIR / "sampled_users_corrected.csv"

    user_rows = []

    for user_id in valid_users:
        n = user_counts[user_id]
        user_rows.append({
            "user_id": user_id,
            "final_graph_rating_count": n,
            "sample_dataset_rating_count": n,
            "stratum": get_stratum(n),
        })

    user_rows.sort(
        key=lambda x: (
            x["stratum"],
            x["user_id"]
        )
    )

    with sampled_users.open(
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=[
                "user_id",
                "final_graph_rating_count",
                "sample_dataset_rating_count",
                "stratum",
            ]
        )

        writer.writeheader()
        writer.writerows(user_rows)

    # --------------------------------------------------------
    # PASS 5: sampling distribution
    # --------------------------------------------------------
    print("\n5. Membuat sampling_distribution_corrected.csv...")

    strata_counts = Counter(
        get_stratum(n)
        for n in user_counts.values()
        if n >= MIN_USER_RATINGS
    )

    sampling_file = DATASET_DIR / "sampling_distribution_corrected.csv"

    with sampling_file.open(
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=[
                "stratum",
                "rating_range",
                "available_users",
                "actual_sample",
            ]
        )

        writer.writeheader()

        for stratum, label in [
            ("10-20", "10-20"),
            ("21-50", "21-50"),
            ("51-100", "51-100"),
            (">100", "101+"),
        ]:

            count = strata_counts[stratum]

            writer.writerow({
                "stratum": stratum,
                "rating_range": label,
                "available_users": count,
                "actual_sample": count,
            })

            print(
                f"  {stratum:>7}: {count:,} users"
            )

    # --------------------------------------------------------
    # PASS 6: final summary
    # --------------------------------------------------------
    print("\n6. Membuat final_dataset_summary_corrected.csv...")

    n_users = len(valid_users)
    n_books = len(book_counts)

    possible_pairs = n_users * n_books
    density = (
        corrected_rows / possible_pairs
        if possible_pairs
        else 0
    )

    summary_file = DATASET_DIR / "final_dataset_summary_corrected.csv"

    summary_rows = [
        ("min_user_ratings", MIN_USER_RATINGS),
        ("min_book_ratings", MIN_BOOK_RATINGS),
        ("requested_sample_size", 50000),
        ("actual_final_users", n_users),
        ("final_books", n_books),
        ("final_interactions", corrected_rows),
        ("possible_user_book_pairs", possible_pairs),
        ("density_percent", density * 100),
        ("sparsity_percent", (1 - density) * 100),
        ("removed_users_below_10", len(removed_users)),
    ]

    for rating in sorted(rating_counts):
        summary_rows.append(
            (
                f"rating_{rating}_count",
                rating_counts[rating]
            )
        )

    with summary_file.open(
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as f:

        writer = csv.writer(f)
        writer.writerow(["metric", "value"])
        writer.writerows(summary_rows)

    print("\n" + "=" * 70)
    print("KOREKSI SELESAI")
    print("=" * 70)

    print(f"Final users        : {n_users:,}")
    print(f"Final books        : {n_books:,}")
    print(f"Final interactions : {corrected_rows:,}")
    print(f"Density            : {density * 100:.6f}%")
    print(f"Sparsity           : {(1 - density) * 100:.6f}%")

    print("\nFile hasil koreksi:")
    print(f"  {corrected_interactions.name}")
    print(f"  {corrected_books.name}")
    print(f"  {sampled_users.name}")
    print(f"  {sampling_file.name}")
    print(f"  {summary_file.name}")

    print("\nDataset asli TIDAK dihapus.")
    print("Gunakan file *_corrected untuk tahap berikutnya.")


if __name__ == "__main__":
    main()
