import csv
import gzip
from collections import defaultdict
from pathlib import Path

# ============================================================
# 08b - PREPARE CORRECT COLD-START EVALUATION
# ============================================================
#
# Tujuan:
# Membuat profil KNOWN untuk eksperimen cold-start berdasarkan
# TRAIN SET SAJA.
#
# Ini memperbaiki desain cold-start sebelumnya yang mengambil
# known/test dari seluruh histori final.
#
# Evaluasi final akan menggunakan:
#
#   TRAIN 80%
#       |
#       +--> full training -> standard model
#       |
#       +--> first K ratings -> cold-start user profile
#                                      |
#                                      v
#                                  recommendation
#                                      |
#                                      v
#                                  SAME TEST
#
# K = 1, 3, 5
#
# Output:
#   07_train_test_split/
#   └── cold_start_corrected/
#       ├── known_1.csv.gz
#       ├── known_3.csv.gz
#       ├── known_5.csv.gz
#       ├── cold_start_summary.csv
#       └── README_cold_start.txt
#
# Test tidak diduplikasi karena ketiga skenario menggunakan
# test.csv.gz yang sama.
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

SPLIT_DIR = BASE_DIR / "07_train_test_split"
OUTPUT_DIR = SPLIT_DIR / "cold_start_corrected"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TRAIN_FILE = SPLIT_DIR / "train.csv.gz"
TEST_FILE = SPLIT_DIR / "test.csv.gz"

COLD_START_LEVELS = [1, 3, 5]

INPUT_COLUMNS = [
    "user_id",
    "book_id",
    "rating",
    "is_read",
    "date_added",
    "date_updated",
]


def read_train_by_user():
    print("\n" + "=" * 70)
    print("1. MEMBACA TRAIN SET")
    print("=" * 70)

    if not TRAIN_FILE.exists():
        raise FileNotFoundError(
            f"Train file tidak ditemukan:\n{TRAIN_FILE}"
        )

    users = defaultdict(list)
    total_rows = 0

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
            total_rows += 1

    print(f"Train interactions : {total_rows:,}")
    print(f"Train users        : {len(users):,}")

    return users


def validate_test_users(users):
    print("\n" + "=" * 70)
    print("2. VALIDASI TEST SET")
    print("=" * 70)

    if not TEST_FILE.exists():
        raise FileNotFoundError(
            f"Test file tidak ditemukan:\n{TEST_FILE}"
        )

    test_users = set()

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

            if user_id:
                test_users.add(user_id)

    common_users = set(users) & test_users

    print(f"Users di train : {len(users):,}")
    print(f"Users di test  : {len(test_users):,}")
    print(f"Common users   : {len(common_users):,}")

    if len(common_users) != len(users):
        missing = set(users) - test_users

        print(
            f"WARNING: {len(missing):,} user train "
            "tidak ditemukan pada test."
        )

    return test_users


def make_cold_start_files(users):
    print("\n" + "=" * 70)
    print("3. MEMBUAT COLD-START USER PROFILES")
    print("=" * 70)

    summary_rows = []

    for k in COLD_START_LEVELS:
        output_path = (
            OUTPUT_DIR /
            f"known_{k}.csv.gz"
        )

        eligible_users = 0
        known_interactions = 0
        insufficient_users = 0

        with gzip.open(
            output_path,
            "wt",
            encoding="utf-8",
            newline=""
        ) as f:

            writer = csv.DictWriter(
                f,
                fieldnames=INPUT_COLUMNS
            )

            writer.writeheader()

            for user_id in sorted(users):
                rows = users[user_id]

                # Dataset final memiliki >=10 ratings/user.
                # Setelah split 80/20, user tetap memiliki
                # minimal 8 ratings pada train.
                if len(rows) < k:
                    insufficient_users += 1
                    continue

                # TRAIN sudah chronological dari tahap 07.
                # Ambil K interaction pertama sebagai known profile.
                known_rows = rows[:k]

                for row in known_rows:
                    writer.writerow({
                        key: row.get(key, "")
                        for key in INPUT_COLUMNS
                    })

                eligible_users += 1
                known_interactions += k

        summary_rows.append({
            "scenario": f"K={k}",
            "known_ratings_per_user": k,
            "eligible_users": eligible_users,
            "known_interactions": known_interactions,
            "users_insufficient": insufficient_users,
            "evaluation_test_file": TEST_FILE.name,
            "output_file": output_path.name,
        })

        print(
            f"K={k}: "
            f"users={eligible_users:,} | "
            f"known={known_interactions:,} | "
            f"insufficient={insufficient_users:,}"
        )

    return summary_rows


def save_summary(summary_rows):
    path = OUTPUT_DIR / "cold_start_summary.csv"

    with path.open(
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=[
                "scenario",
                "known_ratings_per_user",
                "eligible_users",
                "known_interactions",
                "users_insufficient",
                "evaluation_test_file",
                "output_file",
            ]
        )

        writer.writeheader()
        writer.writerows(summary_rows)

    print(f"\nSaved: {path}")


def save_readme():
    path = OUTPUT_DIR / "README_cold_start.txt"

    text = """CORRECTED COLD-START EVALUATION

Tujuan:
Menguji performa recommender ketika model hanya memiliki
1, 3, atau 5 rating awal sebagai informasi preferensi user.

SUMBER DATA:
- Train: ../train.csv.gz
- Test: ../test.csv.gz

DESAIN:
1. Train/test utama tetap 80:20 chronological.
2. Profil cold-start diambil dari TRAIN SAJA.
3. K=1 -> 1 rating pertama pada train sebagai known profile.
4. K=3 -> 3 rating pertama pada train sebagai known profile.
5. K=5 -> 5 rating pertama pada train sebagai known profile.
6. Semua skenario dievaluasi terhadap TEST YANG SAMA.
7. Test tidak digunakan untuk membentuk known profile.

INTERPRETASI:
- K=1 mensimulasikan user dengan informasi preferensi sangat minim.
- K=3 mensimulasikan user baru dengan sedikit histori.
- K=5 memberikan sedikit lebih banyak informasi preferensi.

PENTING UNTUK MODEL:
Popularity baseline:
- Popularity tetap dihitung dari full TRAIN.
- Known profile hanya digunakan untuk menghapus buku yang
  sudah diketahui user dari candidate recommendation.

Collaborative Filtering / Content-Based / Hybrid:
- Untuk eksperimen cold-start, model harus menggunakan
  known_1.csv.gz / known_3.csv.gz / known_5.csv.gz sebagai
  informasi user yang tersedia.
- TEST tetap test.csv.gz yang sama.

JANGAN gunakan file cold_start_1_known.csv.gz,
cold_start_3_known.csv.gz, atau cold_start_5_known.csv.gz
dari eksperimen lama sebagai hasil cold-start final.
File tersebut disimpan sebagai eksperimen awal.
"""

    path.write_text(
        text,
        encoding="utf-8"
    )

    print(f"Saved: {path}")


def main():
    print("=" * 70)
    print("08b - CORRECT COLD-START PREPARATION")
    print("=" * 70)

    users = read_train_by_user()
    test_users = validate_test_users(users)

    summary_rows = make_cold_start_files(users)

    save_summary(summary_rows)
    save_readme()

    print("\n" + "=" * 70)
    print("08b - COLD-START PREPARATION SELESAI")
    print("=" * 70)

    print(f"Output folder: {OUTPUT_DIR}")

    print("\nFile:")
    print("  - known_1.csv.gz")
    print("  - known_3.csv.gz")
    print("  - known_5.csv.gz")
    print("  - cold_start_summary.csv")
    print("  - README_cold_start.txt")

    print("\nEvaluation test:")
    print(f"  - {TEST_FILE}")

    print("\nDesain final:")
    print("  TRAIN -> known K ratings -> model -> SAME TEST")


if __name__ == "__main__":
    main()
