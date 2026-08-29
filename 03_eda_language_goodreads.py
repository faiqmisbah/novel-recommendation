import gzip
import json
import csv
import time
from pathlib import Path
from collections import Counter

# ============================================================
# Goodreads Fantasy & Paranormal
# EDA Tahap 3 - Analisis Bahasa
# ============================================================
#
# Tujuan:
# Menentukan apakah research sebaiknya:
# 1) English-only,
# 2) multilingual, atau
# 3) multilingual dengan strategi khusus untuk NLP.
#
# File yang dibutuhkan:
# goodreads_books_fantasy_paranormal.json.gz
#
# File asli TIDAK diubah.
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "eda_output"
OUTPUT_DIR.mkdir(exist_ok=True)

BOOKS_FILE = BASE_DIR / "goodreads_books_fantasy_paranormal.json.gz"


def normalize_language(value):
    """Normalisasi kode bahasa agar variasi seperti en-US/en-GB mudah dihitung."""
    if value is None:
        return "(empty)"

    value = str(value).strip().lower()

    if value == "":
        return "(empty)"

    mapping = {
        "en-us": "English",
        "en-gb": "English",
        "en": "English",
        "eng": "English",

        "es": "Spanish",
        "spa": "Spanish",
        "es-es": "Spanish",

        "fr": "French",
        "fre": "French",
        "fra": "French",

        "de": "German",
        "ger": "German",
        "deu": "German",

        "it": "Italian",
        "ita": "Italian",

        "pt": "Portuguese",
        "por": "Portuguese",

        "ru": "Russian",
        "rus": "Russian",

        "ja": "Japanese",
        "jpn": "Japanese",

        "zh": "Chinese",
        "zho": "Chinese",
        "chi": "Chinese",

        "ko": "Korean",
        "kor": "Korean",

        "nl": "Dutch",
        "dut": "Dutch",
        "nld": "Dutch",

        "pl": "Polish",
        "pol": "Polish",

        "sv": "Swedish",
        "swe": "Swedish",

        "da": "Danish",
        "dan": "Danish",

        "no": "Norwegian",
        "nor": "Norwegian",

        "fi": "Finnish",
        "fin": "Finnish",

        "cs": "Czech",
        "cze": "Czech",
        "ces": "Czech",

        "hu": "Hungarian",
        "hun": "Hungarian",

        "tr": "Turkish",
        "tur": "Turkish",

        "el": "Greek",
        "gre": "Greek",
        "ell": "Greek",

        "ar": "Arabic",
        "ara": "Arabic",

        "he": "Hebrew",
        "heb": "Hebrew",

        "ro": "Romanian",
        "rum": "Romanian",
        "ron": "Romanian",

        "uk": "Ukrainian",
        "ukr": "Ukrainian",

        "vi": "Vietnamese",
        "vie": "Vietnamese",

        "id": "Indonesian",
        "ind": "Indonesian",

        "th": "Thai",
        "tha": "Thai",

        "bg": "Bulgarian",
        "bul": "Bulgarian",

        "hr": "Croatian",
        "hrv": "Croatian",

        "sk": "Slovak",
        "slo": "Slovak",
        "slk": "Slovak",

        "sl": "Slovenian",
        "slv": "Slovenian",

        "et": "Estonian",
        "est": "Estonian",

        "lv": "Latvian",
        "lav": "Latvian",

        "lt": "Lithuanian",
        "lit": "Lithuanian",

        "fa": "Persian",
        "per": "Persian",
        "fas": "Persian",

        "sr": "Serbian",
        "srp": "Serbian",

        "ca": "Catalan",
        "cat": "Catalan",

        "gl": "Galician",
        "glg": "Galician",

        "unknown": "(unknown)",
    }

    return mapping.get(value, value)


def safe_int(value):
    try:
        if value is None or str(value).strip() == "":
            return 0
        return int(float(value))
    except (ValueError, TypeError):
        return 0


def has_description(value):
    return isinstance(value, str) and bool(value.strip())


def parse_shelves(value):
    if not isinstance(value, list):
        return set()

    result = set()

    for item in value:
        if isinstance(item, dict):
            name = item.get("name")
            if name:
                result.add(str(name).strip().lower())

    return result


def main():
    print("=" * 70)
    print("GOODREADS FANTASY & PARANORMAL - EDA TAHAP 3")
    print("Fokus: DISTRIBUSI BAHASA")
    print("=" * 70)

    if not BOOKS_FILE.exists():
        print("\nERROR: File tidak ditemukan:")
        print(f"  {BOOKS_FILE}")
        input("\nTekan Enter untuk keluar...")
        return

    language_counter = Counter()
    language_description_counter = Counter()
    language_rating_count = Counter()

    # Tambahan: lihat bahasa pada kandidat yang mempunyai shelf
    # novel/fiction/fantasy.
    candidate_language_counter = Counter()

    total_books = 0
    empty_language = 0

    start = time.time()

    with gzip.open(BOOKS_FILE, "rt", encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            line = line.strip()

            if not line:
                continue

            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue

            total_books += 1

            language_raw = row.get("language_code", "")
            language = normalize_language(language_raw)

            if language == "(empty)":
                empty_language += 1

            language_counter[language] += 1

            if has_description(row.get("description", "")):
                language_description_counter[language] += 1

            language_rating_count[language] += safe_int(
                row.get("ratings_count", 0)
            )

            shelves = parse_shelves(row.get("popular_shelves"))

            is_candidate = bool(
                shelves.intersection({
                    "novel",
                    "novels",
                    "fiction",
                    "fantasy",
                    "fantasy-fiction",
                    "fantasy-novel",
                    "fantasy-novels",
                })
            )

            if is_candidate:
                candidate_language_counter[language] += 1

            if i % 50_000 == 0:
                elapsed = time.time() - start
                print(
                    f"  {i:,} books | "
                    f"{elapsed:.1f} detik"
                )

    print("\n" + "=" * 70)
    print("HASIL UTAMA")
    print("=" * 70)

    print(f"Total books                  : {total_books:,}")
    print(f"Language kosong              : {empty_language:,}")

    if total_books:
        print(
            f"Persentase language kosong   : "
            f"{empty_language / total_books * 100:.2f}%"
        )

    print("\nDISTRIBUSI BAHASA:")
    print("-" * 55)

    language_rows = []

    for language, count in language_counter.most_common():
        description_count = language_description_counter[language]
        total_ratings = language_rating_count[language]

        pct = count / total_books * 100 if total_books else 0
        desc_pct = description_count / count * 100 if count else 0

        print(
            f"{language:25s} "
            f"{count:>10,} "
            f"({pct:6.2f}%) "
            f"| desc: {desc_pct:6.2f}%"
        )

        language_rows.append({
            "language": language,
            "book_count": count,
            "book_percentage": round(pct, 4),
            "description_count": description_count,
            "description_percentage": round(desc_pct, 4),
            "total_metadata_ratings_count": total_ratings,
        })

    print("\n" + "=" * 70)
    print("BAHASA PADA KANDIDAT NOVEL/FANTASY/ FICTION")
    print("=" * 70)

    candidate_total = sum(candidate_language_counter.values())

    print(f"Total candidate books: {candidate_total:,}")

    candidate_rows = []

    for language, count in candidate_language_counter.most_common():
        pct = count / candidate_total * 100 if candidate_total else 0

        print(
            f"{language:25s} "
            f"{count:>10,} "
            f"({pct:6.2f}%)"
        )

        candidate_rows.append({
            "language": language,
            "candidate_book_count": count,
            "percentage_of_candidates": round(pct, 4),
        })

    # --------------------------------------------------------
    # Ringkasan opsi penelitian
    # --------------------------------------------------------

    english_count = language_counter["English"]
    english_pct = english_count / total_books * 100 if total_books else 0

    nonempty_count = total_books - empty_language
    nonempty_pct = nonempty_count / total_books * 100 if total_books else 0

    candidate_english = candidate_language_counter["English"]
    candidate_english_pct = (
        candidate_english / candidate_total * 100
        if candidate_total else 0
    )

    summary = [
        ["metric", "value"],
        ["total_books", total_books],
        ["english_books", english_count],
        ["english_percentage", round(english_pct, 4)],
        ["empty_language_books", empty_language],
        ["empty_language_percentage", round(
            empty_language / total_books * 100, 4
        ) if total_books else 0],
        ["books_with_nonempty_language", nonempty_count],
        ["books_with_nonempty_language_percentage", round(
            nonempty_pct, 4
        )],
        ["candidate_books", candidate_total],
        ["candidate_english_books", candidate_english],
        ["candidate_english_percentage", round(
            candidate_english_pct, 4
        ) if candidate_total else 0],
    ]

    summary_path = OUTPUT_DIR / "language_analysis_summary.csv"

    with summary_path.open(
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as f:
        writer = csv.writer(f)
        writer.writerows(summary)

    language_path = OUTPUT_DIR / "language_distribution.csv"

    with language_path.open(
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=language_rows[0].keys()
        )
        writer.writeheader()
        writer.writerows(language_rows)

    candidate_path = OUTPUT_DIR / "candidate_language_distribution.csv"

    with candidate_path.open(
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=candidate_rows[0].keys()
        )
        writer.writeheader()
        writer.writerows(candidate_rows)

    print("\nFILE OUTPUT:")
    print(f"  - {summary_path}")
    print(f"  - {language_path}")
    print(f"  - {candidate_path}")

    print("\n" + "=" * 70)
    print("EDA TAHAP 3 SELESAI")
    print("=" * 70)

    print("\nKirimkan kepada saya:")
    print("  1. language_analysis_summary.csv")
    print("  2. language_distribution.csv")
    print("  3. candidate_language_distribution.csv")
    print("\nAtau cukup kirim screenshot bagian:")
    print("  DISTRIBUSI BAHASA")
    print("  BAHASA PADA KANDIDAT NOVEL/FANTASY/FICTION")


if __name__ == "__main__":
    main()
