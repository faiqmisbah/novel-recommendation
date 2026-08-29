import gzip
import json
import csv
import time
from pathlib import Path
from collections import Counter

# ============================================================
# Goodreads Fantasy & Paranormal - Initial Data Exploration
# ============================================================
# Folder yang diharapkan:
# D:\Project\dataanalysis\novel-recommender\
#
# Letakkan script ini di folder yang sama dengan 3 file:
# - goodreads_books_fantasy_paranormal.json.gz
# - goodreads_interactions_fantasy_paranormal.json.gz
# - goodreads_reviews_fantasy_paranormal.json.gz
#
# Script membaca .json.gz secara streaming/baris demi baris.
# File asli TIDAK diubah.
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "eda_output"
OUTPUT_DIR.mkdir(exist_ok=True)

FILES = {
    "books": BASE_DIR / "goodreads_books_fantasy_paranormal.json.gz",
    "interactions": BASE_DIR / "goodreads_interactions_fantasy_paranormal.json.gz",
    "reviews": BASE_DIR / "goodreads_reviews_fantasy_paranormal.json.gz",
}

SAMPLE_SIZE = 5


def format_seconds(seconds):
    if seconds < 60:
        return f"{seconds:.1f} detik"
    minutes = seconds / 60
    if minutes < 60:
        return f"{minutes:.1f} menit"
    return f"{minutes / 60:.1f} jam"


def inspect_file(path, name):
    print("\n" + "=" * 70)
    print(f"DATASET: {name.upper()}")
    print(f"FILE   : {path.name}")
    print("=" * 70)

    if not path.exists():
        print("ERROR: File tidak ditemukan.")
        return None

    row_count = 0
    sample_rows = []
    field_counter = Counter()
    missing_counter = Counter()
    value_examples = {}

    # Counter untuk rating jika field "rating" tersedia
    rating_counter = Counter()

    # Exact unique ID menggunakan set.
    # Untuk dataset Fantasy ini relatif aman karena jumlah book/user
    # jauh lebih kecil daripada jumlah interaction.
    unique_users = set()
    unique_books = set()

    start = time.time()

    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue

            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                print(f"WARNING: JSON tidak valid pada baris sekitar {row_count + 1}")
                continue

            row_count += 1

            if len(sample_rows) < SAMPLE_SIZE:
                sample_rows.append(row)

            for key in row.keys():
                field_counter[key] += 1

                if key not in value_examples and row[key] not in (None, "", [], {}):
                    value_examples[key] = row[key]

                value = row.get(key)
                if value is None or value == "" or value == [] or value == {}:
                    missing_counter[key] += 1

            # Rating
            if "rating" in row:
                rating_counter[str(row.get("rating"))] += 1

            # User / book ID
            for user_key in ("user_id", "userId", "user"):
                if user_key in row and row[user_key] not in (None, ""):
                    unique_users.add(str(row[user_key]))
                    break

            for book_key in ("book_id", "bookId", "book"):
                if book_key in row and row[book_key] not in (None, ""):
                    unique_books.add(str(row[book_key]))
                    break

            if row_count % 1_000_000 == 0:
                elapsed = time.time() - start
                print(
                    f"  {row_count:,} baris | "
                    f"{format_seconds(elapsed)}"
                )

    elapsed = time.time() - start

    print(f"\nJumlah record        : {row_count:,}")
    print(f"Jumlah field unik    : {len(field_counter)}")
    print(f"Unique user ID       : {len(unique_users):,}" if unique_users else "Unique user ID       : -")
    print(f"Unique book ID       : {len(unique_books):,}" if unique_books else "Unique book ID       : -")
    print(f"Waktu baca           : {format_seconds(elapsed)}")

    print("\nKOLOM / FIELD:")
    for field in sorted(field_counter):
        print(f"  - {field}")

    print("\nMISSING VALUE:")
    for field in sorted(field_counter):
        missing = missing_counter[field]
        pct = (missing / row_count * 100) if row_count else 0
        print(f"  - {field}: {missing:,} ({pct:.2f}%)")

    if rating_counter:
        print("\nDISTRIBUSI RATING:")
        for rating, count in sorted(
            rating_counter.items(),
            key=lambda x: float(x[0]) if x[0].replace(".", "", 1).isdigit() else x[0]
        ):
            print(f"  - Rating {rating}: {count:,}")

    print("\nCONTOH 5 RECORD:")
    for i, row in enumerate(sample_rows, 1):
        print(f"\n--- Record {i} ---")
        print(json.dumps(row, ensure_ascii=False, indent=2)[:4000])

    # Simpan ringkasan ke CSV
    summary_path = OUTPUT_DIR / f"{name}_summary.csv"
    with summary_path.open("w", newline="", encoding="utf-8-sig") as out:
        writer = csv.writer(out)
        writer.writerow(["field", "non_null_count", "missing_count", "missing_percent", "example"])

        for field in sorted(field_counter):
            missing = missing_counter[field]
            non_null = row_count - missing
            pct = (missing / row_count * 100) if row_count else 0
            example = value_examples.get(field, "")
            if isinstance(example, (dict, list)):
                example = json.dumps(example, ensure_ascii=False)
            writer.writerow([field, non_null, missing, f"{pct:.2f}", str(example)[:1000]])

    print(f"\nRingkasan disimpan: {summary_path}")

    # Simpan sample JSON
    sample_path = OUTPUT_DIR / f"{name}_sample.json"
    with sample_path.open("w", encoding="utf-8") as out:
        json.dump(sample_rows, out, ensure_ascii=False, indent=2)

    print(f"Sample disimpan    : {sample_path}")

    return {
        "dataset": name,
        "file": path.name,
        "records": row_count,
        "fields": sorted(field_counter),
        "unique_users": len(unique_users),
        "unique_books": len(unique_books),
        "elapsed_seconds": round(elapsed, 2),
    }


def main():
    print("=" * 70)
    print("GOODREADS FANTASY & PARANORMAL - INITIAL EDA")
    print("=" * 70)
    print(f"Folder kerja: {BASE_DIR}")
    print(f"Output      : {OUTPUT_DIR}")

    missing_files = [p.name for p in FILES.values() if not p.exists()]

    if missing_files:
        print("\nERROR: File berikut belum ditemukan:")
        for name in missing_files:
            print(f"  - {name}")
        print("\nPastikan script berada di folder yang sama dengan dataset.")
        input("\nTekan Enter untuk keluar...")
        return

    results = []

    # Urutan books -> interactions -> reviews.
    # Interactions/reviews dapat membutuhkan waktu cukup lama.
    for name, path in FILES.items():
        result = inspect_file(path, name)
        if result:
            results.append(result)

    report_path = OUTPUT_DIR / "eda_overview.csv"
    with report_path.open("w", newline="", encoding="utf-8-sig") as out:
        writer = csv.DictWriter(
            out,
            fieldnames=[
                "dataset",
                "file",
                "records",
                "fields",
                "unique_users",
                "unique_books",
                "elapsed_seconds",
            ],
        )
        writer.writeheader()
        writer.writerows(results)

    print("\n" + "=" * 70)
    print("SELESAI")
    print("=" * 70)
    print(f"Laporan utama: {report_path}")
    print(f"Folder output: {OUTPUT_DIR}")
    print("\nKirimkan ke saya:")
    print("1. Screenshot bagian ringkasan tiap dataset, atau")
    print("2. File 'eda_overview.csv' + tiga file *_summary.csv.")
    print("\nJANGAN upload dataset .gz yang besar jika tidak diperlukan.")


if __name__ == "__main__":
    main()
