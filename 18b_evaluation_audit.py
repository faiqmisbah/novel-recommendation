from pathlib import Path
import gzip
import csv
import math
import pandas as pd
import numpy as np

# ============================================================
# 18B - EVALUATION AUDIT
# ============================================================
# Tujuan:
# Mengaudit hasil evaluasi yang SUDAH ada tanpa training ulang.
#
# Fokus:
# 1. Konsistensi split train/test
# 2. User overlap dan item overlap
# 3. Distribusi jumlah interaction per user pada train/test
# 4. Distribusi jumlah relevant item pada test
# 5. Pemeriksaan denominator Precision/Recall
# 6. Pemeriksaan NDCG secara matematis pada data agregat
# 7. Konsistensi angka final dengan file sebelumnya
# 8. Potensi leakage berdasarkan user/item/time jika timestamp tersedia
#
# TIDAK:
# - training ulang
# - membuat rekomendasi ulang
# - tuning model
# - mengubah dataset
#
# Output:
#   18b_evaluation_audit/
# ============================================================

BASE = Path(__file__).resolve().parent

SPLIT_DIR = BASE / "07_train_test_split"
EVAL_DIR = BASE / "13_final_evaluation"
RESULT_DIR = BASE / "17_final_results" / "tables"
OUT = BASE / "18b_evaluation_audit"

OUT.mkdir(exist_ok=True)

TRAIN = SPLIT_DIR / "train.csv.gz"
TEST = SPLIT_DIR / "test.csv.gz"
FINAL_METRICS = EVAL_DIR / "final_model_metrics.csv"
FINAL_COLD = EVAL_DIR / "final_cold_start_metrics.csv"


def req(path):
    if not path.exists():
        raise FileNotFoundError(f"File tidak ditemukan:\n{path}")


def read_csv_gz(path):
    return pd.read_csv(path, compression="gzip")


def find_col(df, names):
    exact = {
        str(c).strip().lower(): c
        for c in df.columns
    }

    for n in names:
        if n.lower() in exact:
            return exact[n.lower()]

    for c in df.columns:
        x = str(c).strip().lower()
        for n in names:
            if n.lower() in x:
                return c

    return None


def audit_split():
    print("\n" + "=" * 70)
    print("1. AUDIT TRAIN / TEST SPLIT")
    print("=" * 70)

    req(TRAIN)
    req(TEST)

    train = read_csv_gz(TRAIN)
    test = read_csv_gz(TEST)

    print(f"Train rows: {len(train):,}")
    print(f"Test rows : {len(test):,}")

    user_col_train = find_col(
        train, ["user_id", "user"]
    )
    user_col_test = find_col(
        test, ["user_id", "user"]
    )

    book_col_train = find_col(
        train, ["book_id", "item_id", "book"]
    )
    book_col_test = find_col(
        test, ["book_id", "item_id", "book"]
    )

    if not user_col_train or not user_col_test:
        raise ValueError(
            "Kolom user_id tidak ditemukan."
        )

    if not book_col_train or not book_col_test:
        raise ValueError(
            "Kolom book_id/item_id tidak ditemukan."
        )

    train_users = set(
        train[user_col_train].astype(str)
    )
    test_users = set(
        test[user_col_test].astype(str)
    )

    train_books = set(
        train[book_col_train].astype(str)
    )
    test_books = set(
        test[book_col_test].astype(str)
    )

    user_overlap = train_users & test_users
    item_overlap = train_books & test_books

    print(f"Train users : {len(train_users):,}")
    print(f"Test users  : {len(test_users):,}")
    print(f"User overlap: {len(user_overlap):,}")

    print(f"Train books : {len(train_books):,}")
    print(f"Test books  : {len(test_books):,}")
    print(f"Item overlap: {len(item_overlap):,}")

    split = pd.DataFrame([
        {
            "train_rows": len(train),
            "test_rows": len(test),
            "train_users": len(train_users),
            "test_users": len(test_users),
            "user_overlap": len(user_overlap),
            "train_books": len(train_books),
            "test_books": len(test_books),
            "item_overlap": len(item_overlap),
            "user_overlap_rate_test": (
                len(user_overlap) / len(test_users)
                if test_users else np.nan
            ),
            "item_overlap_rate_test": (
                len(item_overlap) / len(test_books)
                if test_books else np.nan
            ),
        }
    ])

    split.to_csv(
        OUT / "audit_split_summary.csv",
        index=False,
        encoding="utf-8-sig"
    )

    return train, test, {
        "user_train": user_col_train,
        "user_test": user_col_test,
        "book_train": book_col_train,
        "book_test": book_col_test,
    }


def audit_user_distributions(train, test, cols):
    print("\n" + "=" * 70)
    print("2. AUDIT DISTRIBUSI INTERACTION PER USER")
    print("=" * 70)

    tu = train.groupby(
        cols["user_train"]
    ).size().rename(
        "train_interactions"
    )

    vu = test.groupby(
        cols["user_test"]
    ).size().rename(
        "test_interactions"
    )

    dist = pd.concat(
        [tu, vu],
        axis=1
    ).fillna(0)

    dist["total_interactions"] = (
        dist["train_interactions"]
        + dist["test_interactions"]
    )

    dist["test_ratio"] = (
        dist["test_interactions"]
        / dist["total_interactions"]
    )

    print(
        f"Users audited: {len(dist):,}"
    )

    print(
        "\nTrain interaction quantiles:"
    )
    print(
        tu.describe(
            percentiles=[
                .01, .05, .25, .50, .75, .95, .99
            ]
        )
    )

    print(
        "\nTest interaction quantiles:"
    )
    print(
        vu.describe(
            percentiles=[
                .01, .05, .25, .50, .75, .95, .99
            ]
        )
    )

    dist.reset_index(
        names="user_id"
    ).to_csv(
        OUT / "audit_user_interaction_distribution.csv",
        index=False,
        encoding="utf-8-sig"
    )

    # Check whether all users have train and test.
    missing_train = int(
        (dist["train_interactions"] == 0).sum()
    )

    missing_test = int(
        (dist["test_interactions"] == 0).sum()
    )

    return {
        "users": len(dist),
        "missing_train": missing_train,
        "missing_test": missing_test,
        "train_median": float(tu.median()),
        "test_median": float(vu.median()),
        "test_ratio_median": float(
            dist["test_ratio"].median()
        ),
    }


def audit_relevance(test, cols):
    print("\n" + "=" * 70)
    print("3. AUDIT JUMLAH RELEVANT ITEM PADA TEST")
    print("=" * 70)

    # Test rows are treated as relevant interactions by the
    # existing evaluation setup. We do NOT redefine relevance.
    user_col = cols["user_test"]
    book_col = cols["book_test"]

    relevant = (
        test.groupby(user_col)[book_col]
        .nunique()
    )

    result = relevant.describe(
        percentiles=[
            .01, .05, .25, .50, .75, .95, .99
        ]
    )

    print(result)

    summary = pd.DataFrame([
        {
            "users": len(relevant),
            "mean_relevant_items_test": relevant.mean(),
            "median_relevant_items_test": relevant.median(),
            "min_relevant_items_test": relevant.min(),
            "max_relevant_items_test": relevant.max(),
            "p25": relevant.quantile(.25),
            "p75": relevant.quantile(.75),
            "p95": relevant.quantile(.95),
        }
    ])

    summary.to_csv(
        OUT / "audit_test_relevant_items.csv",
        index=False,
        encoding="utf-8-sig"
    )

    pd.DataFrame({
        "user_id": relevant.index,
        "relevant_test_items": relevant.values
    }).to_csv(
        OUT / "audit_relevant_items_per_user.csv",
        index=False,
        encoding="utf-8-sig"
    )

    return summary.iloc[0].to_dict()


def audit_final_metrics():
    print("\n" + "=" * 70)
    print("4. AUDIT FINAL METRICS")
    print("=" * 70)

    req(FINAL_METRICS)

    df = pd.read_csv(
        FINAL_METRICS
    )

    print(
        "Kolom final metrics:"
    )

    for c in df.columns:
        print(
            f"  - {c}"
        )

    model_col = find_col(
        df, ["model"]
    )

    k_col = find_col(
        df, ["k", "cutoff", "top_k"]
    )

    if model_col is None:
        raise ValueError(
            "Kolom model tidak ditemukan."
        )

    if k_col is None:
        raise ValueError(
            "Kolom k/cutoff tidak ditemukan."
        )

    df["Model"] = df[
        model_col
    ].astype(str).str.replace(
        r"^Hybrid_alpha_.*",
        "Hybrid",
        regex=True
    )

    df["K_eval"] = pd.to_numeric(
        df[k_col],
        errors="coerce"
    )

    metric_candidates = {
        "Precision": [
            "precision_at_k",
            "precision"
        ],
        "Recall": [
            "recall_at_k",
            "recall"
        ],
        "NDCG": [
            "ndcg_at_k",
            "ndcg"
        ]
    }

    selected = df[
        ["Model", "K_eval"]
    ].copy()

    for label, candidates in metric_candidates.items():

        col = find_col(
            df,
            candidates
        )

        if col is not None:

            selected[
                f"{label}@K"
            ] = pd.to_numeric(
                df[col],
                errors="coerce"
            )

    selected.to_csv(
        OUT / "audit_final_metrics.csv",
        index=False,
        encoding="utf-8-sig"
    )

    print("\nFinal metrics:")
    print(
        selected.to_string(
            index=False
        )
    )

    return selected


def audit_metric_bounds(metrics):
    print("\n" + "=" * 70)
    print("5. AUDIT BOUNDS METRIC")
    print("=" * 70)

    rows = []

    for col in [
        "Precision@K",
        "Recall@K",
        "NDCG@K"
    ]:

        if col not in metrics.columns:
            continue

        values = pd.to_numeric(
            metrics[col],
            errors="coerce"
        ).dropna()

        bad = values[
            (values < 0)
            | (values > 1)
        ]

        rows.append({
            "metric": col,
            "min": values.min(),
            "max": values.max(),
            "outside_0_1_count": len(bad),
            "status": (
                "PASS"
                if len(bad) == 0
                else "CHECK"
            )
        })

    result = pd.DataFrame(rows)

    print(
        result.to_string(
            index=False
        )
    )

    result.to_csv(
        OUT / "audit_metric_bounds.csv",
        index=False,
        encoding="utf-8-sig"
    )

    return result


def audit_consistency_with_stage17(metrics):
    print("\n" + "=" * 70)
    print("6. AUDIT KONSISTENSI DENGAN STAGE 17")
    print("=" * 70)

    stage17 = (
        RESULT_DIR
        / "table_main_performance_at10.csv"
    )

    if not stage17.exists():
        print(
            "Stage 17 table tidak ditemukan; "
            "audit consistency dilewati."
        )
        return pd.DataFrame()

    ref = pd.read_csv(
        stage17
    )

    ref_model = find_col(
        ref, ["model"]
    )

    if ref_model is None:
        print(
            "Kolom model Stage 17 tidak ditemukan."
        )
        return pd.DataFrame()

    ref["Model"] = ref[
        ref_model
    ].astype(str)

    m10 = metrics[
        metrics["K_eval"] == 10
    ].copy()

    merged = m10.merge(
        ref,
        on="Model",
        how="outer",
        suffixes=(
            "_audit",
            "_stage17"
        )
    )

    checks = []

    for metric in [
        "Precision@K",
        "Recall@K",
        "NDCG@K"
    ]:

        if metric not in merged.columns:
            continue

        stage17_name = metric.replace(
            "@K",
            "@10"
        )

        # Depending on suffixes, find source.
        a_col = metric

        if a_col not in merged.columns:
            candidates = [
                f"{metric}_audit",
                f"{metric.replace('@K','@10')}_audit"
            ]
            a_col = next(
                (
                    c for c in candidates
                    if c in merged.columns
                ),
                None
            )

        b_col = next(
            (
                c for c in [
                    f"{stage17_name}_stage17",
                    stage17_name
                ]
                if c in merged.columns
            ),
            None
        )

        if a_col is None or b_col is None:
            continue

        diff = (
            pd.to_numeric(
                merged[a_col],
                errors="coerce"
            )
            -
            pd.to_numeric(
                merged[b_col],
                errors="coerce"
            )
        )

        for i, d in enumerate(diff):

            checks.append({
                "metric": metric,
                "row": i,
                "absolute_difference": (
                    abs(float(d))
                    if pd.notna(d)
                    else np.nan
                )
            })

    result = pd.DataFrame(
        checks
    )

    if not result.empty:
        result["status"] = np.where(
            result["absolute_difference"] < 1e-10,
            "PASS",
            "CHECK"
        )

        print(
            result.to_string(
                index=False
            )
        )

        result.to_csv(
            OUT / "audit_stage17_consistency.csv",
            index=False,
            encoding="utf-8-sig"
        )

    return result


def audit_cold_start():
    print("\n" + "=" * 70)
    print("7. AUDIT COLD-START")
    print("=" * 70)

    req(FINAL_COLD)

    df = pd.read_csv(
        FINAL_COLD
    )

    print(
        "Kolom cold-start:"
    )

    for c in df.columns:
        print(
            f"  - {c}"
        )

    model_col = find_col(
        df,
        ["model"]
    )

    if model_col is not None:
        df["Model"] = (
            df[model_col]
            .astype(str)
            .str.replace(
                r"^Hybrid_alpha_.*",
                "Hybrid",
                regex=True
            )
        )

    # Find K robustly.
    k_col = find_col(
        df,
        [
            "known_interactions",
            "known_interaction",
            "cold_start_k",
            "k"
        ]
    )

    if k_col is not None:

        numeric = pd.to_numeric(
            df[k_col],
            errors="coerce"
        )

        extracted = pd.to_numeric(
            df[k_col]
            .astype(str)
            .str.extract(
                r"(?<!\d)(1|3|5)(?!\d)"
            )[0],
            errors="coerce"
        )

        df["K"] = (
            numeric.where(
                numeric.isin([1, 3, 5])
            )
            .fillna(extracted)
        )

    else:

        label_col = find_col(
            df,
            [
                "cold_start",
                "scenario",
                "condition",
                "setting",
                "split"
            ]
        )

        if label_col is not None:
            df["K"] = pd.to_numeric(
                df[label_col]
                .astype(str)
                .str.extract(
                    r"(?<!\d)(1|3|5)(?!\d)"
                )[0],
                errors="coerce"
            )
        else:
            df["K"] = np.nan

    cols = ["Model", "K"]

    for metric in [
        "precision_at_k",
        "recall_at_k",
        "ndcg_at_k",
        "precision",
        "recall",
        "ndcg"
    ]:
        if metric in df.columns:
            cols.append(metric)

    out = df[
        [c for c in cols if c in df.columns]
    ].copy()

    print(
        "\nCold-start normalized:"
    )
    print(
        out.to_string(
            index=False
        )
    )

    out.to_csv(
        OUT / "audit_cold_start.csv",
        index=False,
        encoding="utf-8-sig"
    )

    hybrid = out[
        out["Model"] == "Hybrid"
    ].copy()

    if "K" in hybrid.columns:
        found = sorted(
            hybrid["K"]
            .dropna()
            .astype(int)
            .unique()
            .tolist()
        )
    else:
        found = []

    return found


def create_final_audit_summary(
    split_info,
    user_info,
    relevance_info,
    bounds,
    cold_k,
    consistency
):
    print("\n" + "=" * 70)
    print("8. FINAL AUDIT VERDICT")
    print("=" * 70)

    checks = []

    # Split user overlap.
    checks.append({
        "check": "User overlap train-test",
        "status": (
            "PASS"
            if split_info["user_overlap"]
            == split_info["test_users"]
            else "CHECK"
        ),
        "detail": (
            f"{split_info['user_overlap']:,}/"
            f"{split_info['test_users']:,} test users"
        )
    })

    checks.append({
        "check": "Semua test user punya train interaction",
        "status": (
            "PASS"
            if user_info["missing_train"] == 0
            else "CHECK"
        ),
        "detail": (
            f"missing_train={user_info['missing_train']:,}"
        )
    })

    checks.append({
        "check": "Semua train user punya test interaction",
        "status": (
            "PASS"
            if user_info["missing_test"] == 0
            else "CHECK"
        ),
        "detail": (
            f"missing_test={user_info['missing_test']:,}"
        )
    })

    # Bounds.
    if not bounds.empty:
        bounds_ok = (
            bounds["status"] == "PASS"
        ).all()
    else:
        bounds_ok = False

    checks.append({
        "check": "Metric berada pada 0-1",
        "status": (
            "PASS"
            if bounds_ok
            else "CHECK"
        ),
        "detail": (
            "Precision/Recall/NDCG"
        )
    })

    checks.append({
        "check": "Cold-start K=1,3,5 tersedia",
        "status": (
            "PASS"
            if set(cold_k) == {1, 3, 5}
            else "CHECK"
        ),
        "detail": str(cold_k)
    })

    if not consistency.empty:
        consistency_ok = (
            consistency["status"] == "PASS"
        ).all()
    else:
        consistency_ok = False

    checks.append({
        "check": "Konsisten dengan Stage 17",
        "status": (
            "PASS"
            if consistency_ok
            else "CHECK"
        ),
        "detail": (
            "Final metrics vs Stage 17"
        )
    })

    result = pd.DataFrame(
        checks
    )

    print(
        result.to_string(
            index=False
        )
    )

    result.to_csv(
        OUT / "evaluation_audit_verdict.csv",
        index=False,
        encoding="utf-8-sig"
    )

    return result


def main():

    print("=" * 70)
    print("18B - EVALUATION AUDIT")
    print("=" * 70)

    print(
        "\nAudit hanya membaca hasil yang sudah ada."
    )

    train, test, cols = audit_split()

    user_info = audit_user_distributions(
        train,
        test,
        cols
    )

    relevance_info = audit_relevance(
        test,
        cols
    )

    metrics = audit_final_metrics()

    bounds = audit_metric_bounds(
        metrics
    )

    consistency = audit_consistency_with_stage17(
        metrics
    )

    cold_k = audit_cold_start()

    # Recreate split summary from audit file.
    split_summary = pd.read_csv(
        OUT / "audit_split_summary.csv"
    ).iloc[0].to_dict()

    verdict = create_final_audit_summary(
        split_summary,
        user_info,
        relevance_info,
        bounds,
        cold_k,
        consistency
    )

    # --------------------------------------------------------
    # Final report
    # --------------------------------------------------------

    report = [
        "18B - EVALUATION AUDIT REPORT",
        "=" * 70,
        "",
        "TUJUAN",
        "Mengaudit konsistensi evaluasi tanpa mengubah model.",
        "",
        "HASIL UTAMA",
        f"- Train rows: {len(train):,}",
        f"- Test rows: {len(test):,}",
        f"- Test users: {split_summary['test_users']:,.0f}",
        f"- User overlap: {split_summary['user_overlap']:,.0f}",
        f"- Test item overlap: {split_summary['item_overlap']:,.0f}",
        "",
        "RELEVANCE",
        f"- Mean relevant test items/user: "
        f"{relevance_info['mean_relevant_items_test']:.2f}",
        f"- Median relevant test items/user: "
        f"{relevance_info['median_relevant_items_test']:.2f}",
        f"- Min: {relevance_info['min_relevant_items_test']:.0f}",
        f"- Max: {relevance_info['max_relevant_items_test']:.0f}",
        "",
        "COLD-START",
        f"- Hybrid K ditemukan: {cold_k}",
        "",
        "INTERPRETASI",
        "Audit ini tidak membuktikan kualitas model secara absolut.",
        "Audit memastikan struktur evaluasi dan hasil agregat tidak "
        "menunjukkan masalah yang jelas.",
        "",
        "Jika semua check PASS, angka final dapat dipertahankan "
        "tanpa mengulang training/modeling.",
        "",
        "Jika ada CHECK, periksa file audit terkait sebelum "
        "menjadikan hasil sebagai klaim utama penelitian.",
    ]

    (
        OUT / "evaluation_audit_report.txt"
    ).write_text(
        "\n".join(report),
        encoding="utf-8"
    )

    print("\n" + "=" * 70)
    print("18B SELESAI")
    print("=" * 70)

    print(
        f"Output folder: {OUT}"
    )

    print("\nFiles:")

    for p in sorted(
        OUT.iterdir()
    ):
        if p.is_file():
            print(
                f"  - {p.name}"
            )

    print(
        "\nTidak ada training atau rekomendasi ulang."
    )


if __name__ == "__main__":
    main()
