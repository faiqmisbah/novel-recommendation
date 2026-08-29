import gzip
import json
import math
import time
from pathlib import Path
from collections import Counter, defaultdict

# ============================================================
# Goodreads Fantasy & Paranormal - EDA Tahap 2
# Fokus: Recommender System & Penentuan Dataset Final
# ============================================================
#
# File yang dibutuhkan di folder yang sama:
#   goodreads_books_fantasy_paranormal.json.gz
#   goodreads_interactions_fantasy_paranormal.json.gz
#
# Script ini:
# 1. Menganalisis rating > 0
# 2. Menghitung distribusi rating
# 3. Menghitung jumlah rating per user dan book
# 4. Mengukur sparsity
# 5. Mencoba beberapa threshold filtering
# 6. Menganalisis indikator "novel/fantasy/fiction" dari popular_shelves
# 7. Menghasilkan CSV yang bisa kita gunakan untuk menentukan dataset final
#
# File asli TIDAK diubah.
# Reviews belum diproses pada tahap ini agar komputasi tetap fokus.
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "eda_output"
OUTPUT_DIR.mkdir(exist_ok=True)

BOOKS_FILE = BASE_DIR / "goodreads_books_fantasy_paranormal.json.gz"
INTERACTIONS_FILE = BASE_DIR / "goodreads_interactions_fantasy_paranormal.json.gz"

# Threshold kandidat untuk eksperimen.
USER_THRESHOLDS = [1, 3, 5, 10, 20]
BOOK_THRESHOLDS = [1, 3, 5, 10, 20, 50, 100]

# Shelf yang menjadi indikator awal.
# Ini BUKAN definisi final novel. Hasilnya akan kita evaluasi.
NOVEL_SHELVES = {
    "novel", "novels", "fiction", "fantasy", "fantasy-fiction",
    "fantasy-novel", "fantasy-novels"
}

NON_NOVEL_SHELVES = {
    "poetry", "poems", "picture-books", "children-s-books",
    "childrens", "children", "comics", "graphic-novels",
    "graphic-novel", "manga", "cookbooks", "cooking",
    "textbooks", "textbook", "reference", "essays", "essay"
}


def parse_shelves(value):
    """Mengambil nama shelf dari popular_shelves."""
    if not isinstance(value, list):
        return set()

    shelves = set()
    for item in value:
        if isinstance(item, dict):
            name = item.get("name")
            if name:
                shelves.add(str(name).strip().lower())
    return shelves


def read_books():
    print("\n" + "=" * 70)
    print("1. MEMBACA BOOK METADATA")
    print("=" * 70)

    if not BOOKS_FILE.exists():
        raise FileNotFoundError(f"File tidak ditemukan: {BOOKS_FILE}")

    books = {}
    language_counter = Counter()
    shelf_counter = Counter()

    start = time.time()

    with gzip.open(BOOKS_FILE, "rt", encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue

            row = json.loads(line)
            book_id = str(row.get("book_id", "")).strip()

            if not book_id:
                continue

            shelves = parse_shelves(row.get("popular_shelves"))

            books[book_id] = {
                "title": row.get("title", ""),
                "title_without_series": row.get("title_without_series", ""),
                "description": row.get("description", ""),
                "authors": row.get("authors", []),
                "language_code": str(row.get("language_code", "") or "").strip().lower(),
                "average_rating": row.get("average_rating", ""),
                "ratings_count": row.get("ratings_count", ""),
                "text_reviews_count": row.get("text_reviews_count", ""),
                "publication_year": row.get("publication_year", ""),
                "popular_shelves": shelves,
                "num_pages": row.get("num_pages", ""),
                "is_ebook": row.get("is_ebook", ""),
            }

            language = books[book_id]["language_code"] or "(empty)"
            language_counter[language] += 1

            for shelf in shelves:
                shelf_counter[shelf] += 1

            if i % 50_000 == 0:
                print(f"  {i:,} books dibaca...")

    elapsed = time.time() - start

    print(f"\nTotal book metadata : {len(books):,}")
    print(f"Waktu baca          : {elapsed:.1f} detik")

    print("\nTOP 30 LANGUAGE:")
    for lang, count in language_counter.most_common(30):
        print(f"  {lang:15s} {count:>10,}")

    print("\nTOP 50 POPULAR SHELVES:")
    for shelf, count in shelf_counter.most_common(50):
        print(f"  {shelf:35s} {count:>10,}")

    return books, shelf_counter


def analyze_novel_candidates(books):
    print("\n" + "=" * 70)
    print("2. ANALISIS KANDIDAT NOVEL")
    print("=" * 70)

    results = []

    for book_id, b in books.items():
        shelves = b["popular_shelves"]

        has_novel = bool(shelves & {"novel", "novels"})
        has_fiction = bool(shelves & {"fiction"})
        has_fantasy = bool(shelves & {"fantasy", "fantasy-fiction", "fantasy-novel", "fantasy-novels"})
        has_non_novel = bool(shelves & NON_NOVEL_SHELVES)

        # Kandidat awal: ada indikator novel/fiction/fantasy,
        # dan tidak memiliki indikator kuat non-novel.
        candidate = (has_novel or has_fiction or has_fantasy) and not has_non_novel

        results.append({
            "book_id": book_id,
            "title": b["title"],
            "language_code": b["language_code"],
            "has_novel_shelf": has_novel,
            "has_fiction_shelf": has_fiction,
            "has_fantasy_shelf": has_fantasy,
            "has_non_novel_shelf": has_non_novel,
            "candidate_novel": candidate,
            "description_present": bool(str(b["description"]).strip()),
            "ratings_count": safe_int(b["ratings_count"]),
        })

    candidate_count = sum(r["candidate_novel"] for r in results)
    english_candidate_count = sum(
        r["candidate_novel"] and r["language_code"] in {"eng", "en", "en-us", "en-gb"}
        for r in results
    )

    print(f"Total books                         : {len(results):,}")
    print(f"Kandidat novel awal                 : {candidate_count:,}")
    print(f"Kandidat novel + English indicator  : {english_candidate_count:,}")

    output = OUTPUT_DIR / "novel_candidate_books.csv"

    import csv
    with output.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)

    print(f"\nDetail kandidat disimpan: {output}")

    return {
        r["book_id"]
        for r in results
        if r["candidate_novel"]
    }


def safe_int(value):
    try:
        if value is None or str(value).strip() == "":
            return 0
        return int(float(value))
    except (ValueError, TypeError):
        return 0


def analyze_interactions():
    print("\n" + "=" * 70)
    print("3. ANALISIS INTERAKSI & RATING")
    print("=" * 70)

    if not INTERACTIONS_FILE.exists():
        raise FileNotFoundError(f"File tidak ditemukan: {INTERACTIONS_FILE}")

    user_rating_count = Counter()
    book_rating_count = Counter()
    user_all_interaction_count = Counter()
    book_all_interaction_count = Counter()

    rating_counter = Counter()

    rated_records = 0
    all_records = 0
    zero_rating = 0

    # Simpan user-book pairs yang sudah memiliki rating.
    # Dipakai hanya untuk menghitung duplicate explicit rating.
    pair_seen = set()
    duplicate_rated_pairs = 0

    start = time.time()

    with gzip.open(INTERACTIONS_FILE, "rt", encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue

            row = json.loads(line)
            all_records += 1

            user_id = str(row.get("user_id", "")).strip()
            book_id = str(row.get("book_id", "")).strip()
            rating = safe_int(row.get("rating", 0))

            if user_id:
                user_all_interaction_count[user_id] += 1

            if book_id:
                book_all_interaction_count[book_id] += 1

            rating_counter[rating] += 1

            if rating == 0:
                zero_rating += 1
            else:
                rated_records += 1

                if user_id:
                    user_rating_count[user_id] += 1

                if book_id:
                    book_rating_count[book_id] += 1

                pair = (user_id, book_id)
                if pair in pair_seen:
                    duplicate_rated_pairs += 1
                else:
                    pair_seen.add(pair)

            if i % 1_000_000 == 0:
                elapsed = time.time() - start
                print(
                    f"  {i:,} interactions | "
                    f"rating>0: {rated_records:,} | "
                    f"elapsed: {elapsed / 60:.1f} menit"
                )

    elapsed = time.time() - start

    print("\nRINGKASAN INTERAKSI:")
    print(f"Total interactions          : {all_records:,}")
    print(f"Explicit ratings (rating>0) : {rated_records:,}")
    print(f"Zero ratings                : {zero_rating:,}")

    if all_records:
        print(f"Persentase rating>0         : {rated_records / all_records * 100:.2f}%")
        print(f"Persentase rating=0         : {zero_rating / all_records * 100:.2f}%")

    print(f"Unique users dengan rating  : {len(user_rating_count):,}")
    print(f"Unique books dengan rating  : {len(book_rating_count):,}")
    print(f"Duplicate rated user-book   : {duplicate_rated_pairs:,}")
    print(f"Waktu baca                  : {elapsed / 60:.1f} menit")

    print("\nDISTRIBUSI RATING:")
    for rating in sorted(rating_counter):
        count = rating_counter[rating]
        pct = count / all_records * 100 if all_records else 0
        print(f"  Rating {rating}: {count:>12,} ({pct:6.2f}%)")

    print("\nSTATISTIK RATING PER USER:")
    print_distribution(user_rating_count)

    print("\nSTATISTIK RATING PER BOOK:")
    print_distribution(book_rating_count)

    return {
        "all_records": all_records,
        "rated_records": rated_records,
        "zero_rating": zero_rating,
        "user_rating_count": user_rating_count,
        "book_rating_count": book_rating_count,
        "user_all_interaction_count": user_all_interaction_count,
        "book_all_interaction_count": book_all_interaction_count,
        "rating_counter": rating_counter,
    }


def print_distribution(counter):
    if not counter:
        print("  Tidak ada data.")
        return

    values = list(counter.values())
    values_sorted = sorted(values)

    def percentile(p):
        idx = int(round((len(values_sorted) - 1) * p))
        return values_sorted[idx]

    print(f"  Minimum : {min(values):,}")
    print(f"  Median  : {percentile(0.50):,}")
    print(f"  P75     : {percentile(0.75):,}")
    print(f"  P90     : {percentile(0.90):,}")
    print(f"  P95     : {percentile(0.95):,}")
    print(f"  P99     : {percentile(0.99):,}")
    print(f"  Maximum : {max(values):,}")


def threshold_experiment(user_rating_count, book_rating_count):
    print("\n" + "=" * 70)
    print("4. EKSPERIMEN THRESHOLD USER-BOOK")
    print("=" * 70)

    import csv

    rows = []

    for user_min in USER_THRESHOLDS:
        for book_min in BOOK_THRESHOLDS:
            users = {
                u for u, n in user_rating_count.items()
                if n >= user_min
            }
            books = {
                b for b, n in book_rating_count.items()
                if n >= book_min
            }

            # Perkiraan jumlah interaction tidak dihitung sebagai
            # intersection langsung karena kita tidak menyimpan seluruh
            # 55M edges di memory.
            rows.append({
                "min_ratings_per_user": user_min,
                "min_ratings_per_book": book_min,
                "eligible_users": len(users),
                "eligible_books": len(books),
            })

    path = OUTPUT_DIR / "threshold_experiment.csv"

    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=rows[0].keys()
        )
        writer.writeheader()
        writer.writerows(rows)

    print(f"Hasil threshold disimpan: {path}")

    print("\nJUMLAH USER BERDASARKAN MINIMUM RATING:")
    for threshold in USER_THRESHOLDS:
        count = sum(n >= threshold for n in user_rating_count.values())
        print(f"  >= {threshold:>3} ratings : {count:>10,} users")

    print("\nJUMLAH BOOK BERDASARKAN MINIMUM RATING:")
    for threshold in BOOK_THRESHOLDS:
        count = sum(n >= threshold for n in book_rating_count.values())
        print(f"  >= {threshold:>3} ratings : {count:>10,} books")


def calculate_candidate_statistics(books, candidate_book_ids, interaction_data):
    print("\n" + "=" * 70)
    print("5. STATISTIK KANDIDAT NOVEL + RATING")
    print("=" * 70)

    book_rating_count = interaction_data["book_rating_count"]
    user_rating_count = interaction_data["user_rating_count"]

    candidate_with_rating = {
        b for b in candidate_book_ids
        if b in book_rating_count
    }

    candidate_english = {
        b for b in candidate_book_ids
        if books.get(b, {}).get("language_code") in {"eng", "en", "en-us", "en-gb"}
    }

    candidate_english_with_rating = candidate_english & set(book_rating_count.keys())

    print(f"Kandidat novel awal             : {len(candidate_book_ids):,}")
    print(f"Novel kandidat dengan rating    : {len(candidate_with_rating):,}")
    print(f"Kandidat novel berbahasa Inggris: {len(candidate_english):,}")
    print(f"English + memiliki rating       : {len(candidate_english_with_rating):,}")

    # Statistik ratings_count metadata untuk kandidat
    metadata_counts = [
        safe_int(books[b]["ratings_count"])
        for b in candidate_english_with_rating
        if b in books
    ]

    if metadata_counts:
        print("\nratings_count metadata:")
        print(f"  Minimum : {min(metadata_counts):,}")
        print(f"  Median  : {sorted(metadata_counts)[len(metadata_counts)//2]:,}")
        print(f"  Maximum : {max(metadata_counts):,}")


def save_key_findings(interaction_data):
    import csv

    path = OUTPUT_DIR / "eda2_key_findings.csv"

    total = interaction_data["all_records"]
    rated = interaction_data["rated_records"]
    zero = interaction_data["zero_rating"]

    rows = [
        ["metric", "value"],
        ["total_interactions", total],
        ["explicit_ratings_rating_gt_0", rated],
        ["zero_ratings", zero],
        ["percent_explicit_ratings", round(rated / total * 100, 4) if total else 0],
        ["percent_zero_ratings", round(zero / total * 100, 4) if total else 0],
        ["unique_users_with_rating", len(interaction_data["user_rating_count"])],
        ["unique_books_with_rating", len(interaction_data["book_rating_count"])],
    ]

    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerows(rows)

    print(f"\nKey findings disimpan: {path}")


def main():
    print("=" * 70)
    print("GOODREADS FANTASY & PARANORMAL - EDA TAHAP 2")
    print("Fokus: Recommender System + Cold Start + Dataset Final")
    print("=" * 70)

    if not BOOKS_FILE.exists() or not INTERACTIONS_FILE.exists():
        print("\nERROR: Pastikan dua file berikut berada di folder script:")
        print(f"  - {BOOKS_FILE.name}")
        print(f"  - {INTERACTIONS_FILE.name}")
        input("\nTekan Enter untuk keluar...")
        return

    start = time.time()

    books, shelf_counter = read_books()
    candidate_book_ids = analyze_novel_candidates(books)
    interaction_data = analyze_interactions()

    threshold_experiment(
        interaction_data["user_rating_count"],
        interaction_data["book_rating_count"]
    )

    calculate_candidate_statistics(
        books,
        candidate_book_ids,
        interaction_data
    )

    save_key_findings(interaction_data)

    print("\n" + "=" * 70)
    print("EDA TAHAP 2 SELESAI")
    print("=" * 70)
    print(f"Total waktu: {(time.time() - start) / 60:.1f} menit")
    print(f"Output berada di: {OUTPUT_DIR}")

    print("\nKirimkan kepada saya file:")
    print("  1. eda2_key_findings.csv")
    print("  2. threshold_experiment.csv")
    print("  3. novel_candidate_books.csv")
    print("\nJika tidak ingin upload CSV, kirim screenshot bagian:")
    print("  - RINGKASAN INTERAKSI")
    print("  - DISTRIBUSI RATING")
    print("  - STATISTIK RATING PER USER")
    print("  - STATISTIK RATING PER BOOK")
    print("  - EKSPERIMEN THRESHOLD")


if __name__ == "__main__":
    main()
