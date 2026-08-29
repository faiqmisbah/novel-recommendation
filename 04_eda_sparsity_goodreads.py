import gzip
import json
import csv
import time
from pathlib import Path
from collections import Counter

# ============================================================
# Goodreads Fantasy & Paranormal
# EDA Tahap 4 - Sparsity & Threshold Final
# ============================================================
#
# Tujuan:
# Menentukan kombinasi threshold user-book yang masuk akal
# untuk dataset final recommender system.
#
# Yang diuji:
#   User minimum : 3, 5, 10, 20
#   Book minimum : 5, 10, 20, 50, 100
#
# Catatan:
# - Kita menggunakan explicit rating: rating > 0.
# - Bahasa TIDAK dijadikan filter.
# - Kandidat buku menggunakan hasil EDA tahap 2:
#   novel_candidate_books.csv
#
# File yang dibutuhkan:
#   goodreads_interactions_fantasy_paranormal.json.gz
#   novel_candidate_books.csv
#
# File asli tidak diubah.
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

INPUT_DIR = BASE_DIR / "eda_02_recommender"
OUTPUT_DIR = BASE_DIR / "eda_04_sparsity"
OUTPUT_DIR.mkdir(exist_ok=True)

INTERACTIONS_FILE = BASE_DIR / "goodreads_interactions_fantasy_paranormal.json.gz"
CANDIDATE_FILE = INPUT_DIR / "novel_candidate_books.csv"

USER_THRESHOLDS = [3, 5, 10, 20]
BOOK_THRESHOLDS = [5, 10, 20, 50, 100]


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
            f"File tidak ditemukan: {CANDIDATE_FILE}\n"
            "Pastikan novel_candidate_books.csv dari EDA Tahap 2 "
            "berada di folder eda_output."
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

    print(f"Kandidat novel awal : {len(candidate_books):,}")

    return candidate_books


def collect_ratings(candidate_books):
    print("\n" + "=" * 70)
    print("2. MEMBACA EXPLICIT RATINGS")
    print("=" * 70)

    if not INTERACTIONS_FILE.exists():
        raise FileNotFoundError(
            f"File tidak ditemukan: {INTERACTIONS_FILE}"
        )

    # Kita hanya membutuhkan:
    # user -> jumlah rating
    # book -> jumlah rating
    # user-book pairs untuk kandidat final.
    #
    # Agar penggunaan RAM lebih aman, kita TIDAK menyimpan seluruh
    # 26 juta interaction sebagai DataFrame.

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

            if i % 1_000_000 == 0:
                elapsed = time.time() - start
                print(
                    f"  {i:,} rows dibaca | "
                    f"explicit ratings: {total_explicit:,} | "
                    f"{elapsed / 60:.1f} menit"
                )

    elapsed = time.time() - start

    print("\nHASIL:")
    print(f"Total explicit ratings : {total_explicit:,}")
    print(f"Candidate explicit     : {candidate_explicit:,}")
    print(f"Unique users           : {len(user_counts):,}")
    print(f"Unique books           : {len(book_counts):,}")
    print(f"Waktu                  : {elapsed / 60:.1f} menit")

    return user_counts, book_counts, total_explicit


def calculate_global_thresholds(user_counts, book_counts):
    print("\n" + "=" * 70)
    print("3. DISTRIBUSI THRESHOLD")
    print("=" * 70)

    print("\nUSER:")
    for threshold in USER_THRESHOLDS:
        count = sum(
            n >= threshold
            for n in user_counts.values()
        )
        print(
            f"  User dengan >= {threshold:>3} rating : "
            f"{count:>10,}"
        )

    print("\nBOOK:")
    for threshold in BOOK_THRESHOLDS:
        count = sum(
            n >= threshold
            for n in book_counts.values()
        )
        print(
            f"  Book dengan >= {threshold:>3} rating : "
            f"{count:>10,}"
        )


def calculate_threshold_intersections(
    candidate_books,
    user_counts,
    book_counts
):
    print("\n" + "=" * 70)
    print("4. ANALISIS KOMBINASI THRESHOLD")
    print("=" * 70)

    rows = []

    # Buku harus:
    # - kandidat novel
    # - memiliki jumlah explicit rating >= book threshold
    #
    # User yang eligible:
    # - memiliki jumlah explicit rating >= user threshold
    #
    # Untuk density, kita perlu jumlah edge yang memenuhi KEDUA
    # threshold. Karena kita tidak menyimpan seluruh interaction,
    # kita melakukan pass kedua terhadap file interactions.

    print("\nPass kedua diperlukan untuk menghitung:")
    print("jumlah interaction yang memenuhi kedua threshold.")

    # Kita membuat semua kombinasi threshold sekaligus.
    combinations = [
        (u, b)
        for u in USER_THRESHOLDS
        for b in BOOK_THRESHOLDS
    ]

    eligible_users = {
        threshold: {
            user_id
            for user_id, count in user_counts.items()
            if count >= threshold
        }
        for threshold in USER_THRESHOLDS
    }

    eligible_books = {
        threshold: {
            book_id
            for book_id, count in book_counts.items()
            if count >= threshold and book_id in candidate_books
        }
        for threshold in BOOK_THRESHOLDS
    }

    print("\nJUMLAH ELIGIBLE USER & NOVEL:")
    for u_threshold in USER_THRESHOLDS:
        for b_threshold in BOOK_THRESHOLDS:
            print(
                f"  U>={u_threshold:<2}, "
                f"B>={b_threshold:<3} | "
                f"users={len(eligible_users[u_threshold]):>8,} | "
                f"books={len(eligible_books[b_threshold]):>8,}"
            )

    # Counters untuk jumlah edge per kombinasi
    edge_counts = Counter()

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

            if not user_id or not book_id:
                continue

            # Hanya hitung kandidat novel.
            if book_id not in candidate_books:
                continue

            # Cek kombinasi.
            for u_threshold, b_threshold in combinations:

                if (
                    user_id in eligible_users[u_threshold]
                    and book_id in eligible_books[b_threshold]
                ):
                    edge_counts[(u_threshold, b_threshold)] += 1

            if i % 2_000_000 == 0:
                elapsed = time.time() - start
                print(
                    f"  Pass 2: {i:,} rows | "
                    f"{elapsed / 60:.1f} menit"
                )

    print("\nMENGHITUNG DENSITY / SPARSITY...")

    for u_threshold, b_threshold in combinations:

        n_users = len(eligible_users[u_threshold])
        n_books = len(eligible_books[b_threshold])
        n_interactions = edge_counts[(u_threshold, b_threshold)]

        possible = n_users * n_books

        density = (
            n_interactions / possible
            if possible
            else 0
        )

        sparsity = 1 - density

        rows.append({
            "min_ratings_user": u_threshold,
            "min_ratings_book": b_threshold,
            "users": n_users,
            "books": n_books,
            "explicit_interactions": n_interactions,
            "possible_user_book_pairs": possible,
            "density": density,
            "sparsity": sparsity,
            "density_percent": density * 100,
            "sparsity_percent": sparsity * 100,
        })

    return rows


def save_results(rows):
    print("\n" + "=" * 70)
    print("5. MENYIMPAN HASIL")
    print("=" * 70)

    path = OUTPUT_DIR / "threshold_sparsity_results.csv"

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

    # Buat ranking berdasarkan beberapa indikator sederhana.
    # Ini BUKAN keputusan otomatis final.
    # Hanya membantu kita memilih kandidat yang perlu dibahas.
    ranked = sorted(
        rows,
        key=lambda r: (
            -r["explicit_interactions"],
            r["sparsity"]
        )
    )

    ranking_path = OUTPUT_DIR / "threshold_sparsity_ranked.csv"

    with ranking_path.open(
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=rows[0].keys()
        )

        writer.writeheader()
        writer.writerows(ranked)

    print(f"Saved: {ranking_path}")


def print_recommendation_table(rows):
    print("\n" + "=" * 70)
    print("6. RINGKASAN UNTUK PEMILIHAN DATASET")
    print("=" * 70)

    print(
        f"{'User':>6} {'Book':>7} "
        f"{'Users':>10} {'Books':>10} "
        f"{'Interactions':>15} "
        f"{'Density':>10} {'Sparsity':>10}"
    )

    print("-" * 80)

    for r in rows:
        print(
            f"{r['min_ratings_user']:>6} "
            f"{r['min_ratings_book']:>7} "
            f"{r['users']:>10,} "
            f"{r['books']:>10,} "
            f"{r['explicit_interactions']:>15,} "
            f"{r['density_percent']:>9.4f}% "
            f"{r['sparsity_percent']:>9.4f}%"
        )

    print("\nCATATAN:")
    print("- Density kecil / sparsity besar adalah hal umum pada recommender system.")
    print("- Jangan memilih threshold hanya berdasarkan sparsity.")
    print("- Kita perlu mempertimbangkan jumlah user, jumlah novel,")
    print("  jumlah interaction, dan kebutuhan eksperimen cold-start.")
    print("- Keputusan final akan kita buat setelah melihat hasil CSV.")


def main():
    print("=" * 70)
    print("GOODREADS FANTASY & PARANORMAL - EDA TAHAP 4")
    print("SPARSITY & FINAL THRESHOLD ANALYSIS")
    print("=" * 70)

    if not INTERACTIONS_FILE.exists():
        print("\nERROR: interactions file tidak ditemukan.")
        print(INTERACTIONS_FILE)
        input("\nTekan Enter untuk keluar...")
        return

    if not CANDIDATE_FILE.exists():
        print("\nERROR: novel_candidate_books.csv tidak ditemukan.")
        print(CANDIDATE_FILE)
        print("\nPastikan file tersebut ada di folder:")
        print(INPUT_DIR)
        input("\nTekan Enter untuk keluar...")
        return

    overall_start = time.time()

    candidate_books = load_candidate_books()

    user_counts, book_counts, total_explicit = collect_ratings(
        candidate_books
    )

    calculate_global_thresholds(
        user_counts,
        book_counts
    )

    rows = calculate_threshold_intersections(
        candidate_books,
        user_counts,
        book_counts
    )

    save_results(rows)
    print_recommendation_table(rows)

    print("\n" + "=" * 70)
    print("EDA TAHAP 4 SELESAI")
    print("=" * 70)

    elapsed = (time.time() - overall_start) / 60

    print(f"Total waktu: {elapsed:.1f} menit")
    print(f"Output folder: {OUTPUT_DIR}")

    print("\nKirimkan kepada saya:")
    print("  threshold_sparsity_results.csv")
    print("\nKalau mau lebih mudah, kirim screenshot:")
    print("  RINGKASAN UNTUK PEMILIHAN DATASET")
    print("\nSetelah itu kita akan memilih threshold final")
    print("dan mengunci dataset penelitian.")


if __name__ == "__main__":
    main()
