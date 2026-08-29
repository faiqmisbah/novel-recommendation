import csv
import gzip
from collections import Counter
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "dataset_final"
INTERACTIONS_FILE = DATASET_DIR / "final_interactions.csv.gz"

def get_stratum(n):
    if 10 <= n <= 20:
        return "10-20"
    if 21 <= n <= 50:
        return "21-50"
    if 51 <= n <= 100:
        return "51-100"
    if n > 100:
        return ">100"
    return "unknown"

def main():
    if not INTERACTIONS_FILE.exists():
        raise FileNotFoundError(f"File tidak ditemukan: {INTERACTIONS_FILE}")

    print("=" * 70)
    print("REPAIR FINAL DATASET BOOKKEEPING")
    print("=" * 70)

    user_counts = Counter()
    book_counts = Counter()
    rating_counts = Counter()
    total = 0

    print("\nMembaca final_interactions.csv.gz...")

    with gzip.open(INTERACTIONS_FILE, "rt", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            user_counts[row["user_id"]] += 1
            book_counts[row["book_id"]] += 1
            rating_counts[int(row["rating"])] += 1
            total += 1

    print(f"Interactions : {total:,}")
    print(f"Users        : {len(user_counts):,}")
    print(f"Books        : {len(book_counts):,}")

    # sampled_users.csv
    user_rows = []
    for user_id, n in user_counts.items():
        user_rows.append({
            "user_id": user_id,
            "final_graph_rating_count": n,
            "sample_dataset_rating_count": n,
            "stratum": get_stratum(n)
        })

    user_rows.sort(key=lambda x: (x["stratum"], x["user_id"]))

    sampled_path = DATASET_DIR / "sampled_users.csv"
    with sampled_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "user_id",
            "final_graph_rating_count",
            "sample_dataset_rating_count",
            "stratum"
        ])
        writer.writeheader()
        writer.writerows(user_rows)

    # final_dataset_summary.csv
    possible = len(user_counts) * len(book_counts)
    density = total / possible if possible else 0

    summary = [
        ("min_user_ratings", 10),
        ("min_book_ratings", 20),
        ("sample_size_target", 50000),
        ("random_seed", 42),
        ("final_users", len(user_counts)),
        ("final_books", len(book_counts)),
        ("final_interactions", total),
        ("possible_user_book_pairs", possible),
        ("density_percent", density * 100),
        ("sparsity_percent", (1 - density) * 100),
    ]
    for r in sorted(rating_counts):
        summary.append((f"rating_{r}_count", rating_counts[r]))

    summary_path = DATASET_DIR / "final_dataset_summary.csv"
    with summary_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["metric", "value"])
        writer.writerows(summary)

    # sampling_distribution.csv
    strata = Counter(get_stratum(n) for n in user_counts.values())
    sampling_path = DATASET_DIR / "sampling_distribution.csv"

    with sampling_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "stratum",
            "rating_range",
            "available_users",
            "actual_sample"
        ])
        writer.writeheader()
        for name, label in [
            ("10-20", "10-20"),
            ("21-50", "21-50"),
            ("51-100", "51-100"),
            (">100", "101+")
        ]:
            writer.writerow({
                "stratum": name,
                "rating_range": label,
                "available_users": strata[name],
                "actual_sample": strata[name]
            })

    print("\nREPAIR SELESAI.")
    print(f"Saved: {sampled_path}")
    print(f"Saved: {summary_path}")
    print(f"Saved: {sampling_path}")
    print("\nTidak perlu menjalankan 06_build_final_dataset.py lagi.")

if __name__ == "__main__":
    main()
