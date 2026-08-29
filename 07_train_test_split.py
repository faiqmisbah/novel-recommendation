import csv
import gzip
import random
from collections import defaultdict
from datetime import datetime
from pathlib import Path

# ============================================================
# 07 - TRAIN / TEST SPLIT & COLD-START SPLIT
# ============================================================
#
# Input:
#   dataset_final/final_interactions_corrected.csv.gz
#
# Output:
#   dataset_final/splits/
#       train.csv.gz
#       test.csv.gz
#       cold_start_1_known.csv.gz
#       cold_start_3_known.csv.gz
#       cold_start_5_known.csv.gz
#       cold_start_summary.csv
#       split_summary.csv
#
# Prinsip:
# 1. Setiap user diproses secara individual.
# 2. Split utama menggunakan 80% train dan 20% test.
# 3. Jika tanggal tersedia, interaction diurutkan berdasarkan date_added.
#    Jika tanggal tidak dapat diparse, urutan fallback dibuat
#    secara deterministik menggunakan random seed.
# 4. Minimal 1 interaction tetap disisakan untuk test.
# 5. Cold-start:
#       K=1 -> 1 known rating + sisanya evaluation
#       K=3 -> 3 known ratings + sisanya evaluation
#       K=5 -> 5 known ratings + sisanya evaluation
# 6. Cold-start memakai histori awal user (chronological), sehingga
#    tidak mencampur informasi masa depan ke known profile.
#
# CATATAN:
# File cold_start_K_known.csv.gz berisi seluruh interaction user
# dengan kolom split:
#   - known  : interaction yang diberikan ke model
#   - test   : interaction yang disembunyikan untuk evaluasi
#
# Untuk K=5, semua user final (>=10 ratings) memenuhi syarat.
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "dataset_final"
OUTPUT_DIR = DATASET_DIR / "splits"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

INPUT_FILE = DATASET_DIR / "final_interactions_corrected.csv.gz"

RANDOM_SEED = 42
TRAIN_RATIO = 0.80
COLD_START_LEVELS = [1, 3, 5]

INPUT_COLUMNS = [
    "user_id",
    "book_id",
    "rating",
    "is_read",
    "date_added",
    "date_updated",
]

OUTPUT_COLUMNS = INPUT_COLUMNS + ["split"]


def parse_date(value):
    if value is None:
        return None

    value = str(value).strip()

    if not value:
        return None

    formats = [
        "%Y-%m-%d",
        "%Y/%m/%d",
        "%Y-%m-%d %H:%M:%S",
        "%Y/%m/%d %H:%M:%S",
        "%a %b %d %H:%M:%S %z %Y",
        "%a %b %d %H:%M:%S +0000 %Y",
    ]

    for fmt in formats:
        try:
            return datetime.strptime(value, fmt)
        except ValueError:
            continue

    # Goodreads kadang memiliki ISO timestamp.
    try:
        return datetime.fromisoformat(
            value.replace("Z", "+00:00")
        )
    except ValueError:
        return None


def read_interactions():
    print("\n" + "=" * 70)
    print("1. MEMBACA FINAL INTERACTIONS")
    print("=" * 70)

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"File tidak ditemukan:\n{INPUT_FILE}\n\n"
            "Pastikan final_interactions_corrected.csv.gz "
            "sudah berada di dataset_final/."
        )

    users = defaultdict(list)

    total_rows = 0

    with gzip.open(
        INPUT_FILE,
        "rt",
        encoding="utf-8"
    ) as f:

        reader = csv.DictReader(f)

        for row in reader:
            user_id = str(row["user_id"]).strip()

            if not user_id:
                continue

            users[user_id].append(row)
            total_rows += 1

    print(f"Total interactions : {total_rows:,}")
    print(f"Total users        : {len(users):,}")

    return users


def sort_user_history(rows, user_id):
    """
    Chronological ordering jika date_added tersedia.

    Untuk baris yang tanggalnya sama/tidak tersedia, book_id
    digunakan sebagai tie-breaker agar deterministic.
    """

    parsed = []

    for index, row in enumerate(rows):
        date_value = parse_date(row.get("date_added", ""))

        parsed.append({
            "row": row,
            "date": date_value,
            "original_index": index,
        })

    valid_dates = sum(
        item["date"] is not None
        for item in parsed
    )

    if valid_dates == len(parsed):
        parsed.sort(
            key=lambda x: (
                x["date"],
                x["row"].get("book_id", "")
            )
        )
    elif valid_dates > 0:
        # Tanggal tersedia sebagian.
        # Baris bertanggal diurutkan dahulu; baris tanpa tanggal
        # diletakkan setelahnya dengan tie-breaker deterministic.
        parsed.sort(
            key=lambda x: (
                x["date"] is None,
                x["date"] if x["date"] is not None else datetime.max,
                x["row"].get("book_id", ""),
                x["original_index"],
            )
        )
    else:
        # Tidak ada tanggal yang bisa dipakai.
        # Gunakan random deterministic per user.
        rng = random.Random(
            f"{RANDOM_SEED}_{user_id}"
        )
        rng.shuffle(parsed)

    return [item["row"] for item in parsed], valid_dates


def make_main_split(users):
    print("\n" + "=" * 70)
    print("2. MEMBUAT TRAIN / TEST SPLIT 80:20")
    print("=" * 70)

    train_path = OUTPUT_DIR / "train.csv.gz"
    test_path = OUTPUT_DIR / "test.csv.gz"

    train_count = 0
    test_count = 0
    users_processed = 0
    users_with_date = 0

    with gzip.open(
        train_path,
        "wt",
        encoding="utf-8",
        newline=""
    ) as train_file, gzip.open(
        test_path,
        "wt",
        encoding="utf-8",
        newline=""
    ) as test_file:

        train_writer = csv.DictWriter(
            train_file,
            fieldnames=INPUT_COLUMNS
        )
        test_writer = csv.DictWriter(
            test_file,
            fieldnames=INPUT_COLUMNS
        )

        train_writer.writeheader()
        test_writer.writeheader()

        for user_id in sorted(users):
            rows, valid_dates = sort_user_history(
                users[user_id],
                user_id
            )

            if valid_dates > 0:
                users_with_date += 1

            n = len(rows)

            if n < 2:
                # Secara teori tidak terjadi karena user final >=10.
                continue

            test_size = max(
                1,
                round(n * (1 - TRAIN_RATIO))
            )

            # Pastikan train tetap memiliki minimal 1 interaction.
            test_size = min(
                test_size,
                n - 1
            )

            split_index = n - test_size

            train_rows = rows[:split_index]
            test_rows = rows[split_index:]

            for row in train_rows:
                train_writer.writerow({
                    key: row.get(key, "")
                    for key in INPUT_COLUMNS
                })
                train_count += 1

            for row in test_rows:
                test_writer.writerow({
                    key: row.get(key, "")
                    for key in INPUT_COLUMNS
                })
                test_count += 1

            users_processed += 1

    print(f"Users diproses       : {users_processed:,}")
    print(f"Users dengan tanggal : {users_with_date:,}")
    print(f"Train interactions   : {train_count:,}")
    print(f"Test interactions    : {test_count:,}")
    print(f"Train file           : {train_path}")
    print(f"Test file            : {test_path}")

    return train_count, test_count, users_processed


def make_cold_start_splits(users):
    print("\n" + "=" * 70)
    print("3. MEMBUAT COLD-START SPLITS")
    print("=" * 70)

    summary_rows = []

    for k in COLD_START_LEVELS:
        output_path = OUTPUT_DIR / f"cold_start_{k}_known.csv.gz"

        known_count = 0
        test_count = 0
        eligible_users = 0
        users_with_date = 0

        with gzip.open(
            output_path,
            "wt",
            encoding="utf-8",
            newline=""
        ) as f:

            writer = csv.DictWriter(
                f,
                fieldnames=OUTPUT_COLUMNS
            )

            writer.writeheader()

            for user_id in sorted(users):
                rows, valid_dates = sort_user_history(
                    users[user_id],
                    user_id
                )

                if len(rows) <= k:
                    continue

                eligible_users += 1

                if valid_dates > 0:
                    users_with_date += 1

                # K interaction pertama = known profile.
                known_rows = rows[:k]
                heldout_rows = rows[k:]

                for row in known_rows:
                    output = {
                        key: row.get(key, "")
                        for key in INPUT_COLUMNS
                    }
                    output["split"] = "known"
                    writer.writerow(output)
                    known_count += 1

                for row in heldout_rows:
                    output = {
                        key: row.get(key, "")
                        for key in INPUT_COLUMNS
                    }
                    output["split"] = "test"
                    writer.writerow(output)
                    test_count += 1

        summary_rows.append({
            "cold_start_level": k,
            "known_ratings_per_user": k,
            "eligible_users": eligible_users,
            "users_with_parsed_date": users_with_date,
            "known_interactions": known_count,
            "heldout_interactions": test_count,
            "total_interactions": known_count + test_count,
            "output_file": output_path.name,
        })

        print(
            f"K={k}: users={eligible_users:,} | "
            f"known={known_count:,} | "
            f"test={test_count:,}"
        )

    return summary_rows


def save_summary(
    train_count,
    test_count,
    users_processed,
    cold_rows,
    total_interactions
):
    print("\n" + "=" * 70)
    print("4. MENYIMPAN SUMMARY")
    print("=" * 70)

    split_path = OUTPUT_DIR / "split_summary.csv"

    split_rows = [
        {
            "metric": "source_file",
            "value": INPUT_FILE.name
        },
        {
            "metric": "random_seed",
            "value": RANDOM_SEED
        },
        {
            "metric": "train_ratio",
            "value": TRAIN_RATIO
        },
        {
            "metric": "test_ratio",
            "value": 1 - TRAIN_RATIO
        },
        {
            "metric": "users",
            "value": users_processed
        },
        {
            "metric": "total_interactions",
            "value": total_interactions
        },
        {
            "metric": "train_interactions",
            "value": train_count
        },
        {
            "metric": "test_interactions",
            "value": test_count
        },
        {
            "metric": "train_percent",
            "value": train_count / total_interactions * 100
            if total_interactions else 0
        },
        {
            "metric": "test_percent",
            "value": test_count / total_interactions * 100
            if total_interactions else 0
        },
    ]

    with split_path.open(
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=["metric", "value"]
        )
        writer.writeheader()
        writer.writerows(split_rows)

    cold_path = OUTPUT_DIR / "cold_start_summary.csv"

    with cold_path.open(
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as f:

        if cold_rows:
            writer = csv.DictWriter(
                f,
                fieldnames=cold_rows[0].keys()
            )
            writer.writeheader()
            writer.writerows(cold_rows)

    print(f"Saved: {split_path}")
    print(f"Saved: {cold_path}")


def save_readme():
    path = OUTPUT_DIR / "README_splits.txt"

    text = """TRAIN / TEST & COLD-START SPLITS

Sumber:
dataset_final/final_interactions_corrected.csv.gz

Split utama:
- Per-user chronological split
- 80% interaction awal -> train
- 20% interaction terakhir -> test
- Minimal 1 interaction/user tetap disisakan untuk test

Jika date_added tidak tersedia/tidak dapat diparse:
- digunakan fallback deterministic dengan random seed 42.

Cold-start:
- K=1: 1 known rating + remaining ratings sebagai test
- K=3: 3 known ratings + remaining ratings sebagai test
- K=5: 5 known ratings + remaining ratings sebagai test

File cold-start menyimpan kolom:
- split = known / test

PENTING:
Cold-start file digunakan untuk eksperimen khusus cold-start.
Untuk evaluasi standar gunakan train.csv.gz dan test.csv.gz.

Tidak ada data dari test yang digunakan untuk membangun profil
user pada bagian known.
"""

    path.write_text(text, encoding="utf-8")
    print(f"Saved: {path}")


def main():
    print("=" * 70)
    print("07 - TRAIN / TEST SPLIT & COLD-START")
    print("=" * 70)

    users = read_interactions()

    total_interactions = sum(
        len(rows)
        for rows in users.values()
    )

    train_count, test_count, users_processed = make_main_split(users)

    cold_rows = make_cold_start_splits(users)

    save_summary(
        train_count,
        test_count,
        users_processed,
        cold_rows,
        total_interactions
    )

    save_readme()

    print("\n" + "=" * 70)
    print("SPLIT SELESAI")
    print("=" * 70)

    print(f"Output folder: {OUTPUT_DIR}")

    print("\nFile:")
    print("  - train.csv.gz")
    print("  - test.csv.gz")
    print("  - cold_start_1_known.csv.gz")
    print("  - cold_start_3_known.csv.gz")
    print("  - cold_start_5_known.csv.gz")
    print("  - split_summary.csv")
    print("  - cold_start_summary.csv")
    print("  - README_splits.txt")

    print("\nTahap berikutnya:")
    print("  Baseline Popularity")
    print("  Collaborative Filtering")
    print("  Content-Based Filtering")
    print("  Hybrid Recommendation")
    print("  Cold-Start Evaluation")


if __name__ == "__main__":
    main()
