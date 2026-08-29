from pathlib import Path
import pandas as pd
import numpy as np

# ============================================================
# 17 - FINALIZE RESULTS & METRICS
# ============================================================
# Tujuan:
# - Menggabungkan hasil evaluasi final model
# - Menentukan tabel utama untuk paper/PPT
# - Menyiapkan tabel cold-start Hybrid
# - Menyiapkan tabel quality/diversity
# - Menghasilkan ringkasan interpretasi berbasis angka
#
# TIDAK:
# - training ulang
# - menghitung rekomendasi ulang
# - membaca raw 55M interactions
#
# Input:
#   13_final_evaluation/
#   15b_corrected_analysis/
#
# Output:
#   17_final_results/
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

FINAL_DIR = BASE_DIR / "13_final_evaluation"
QUALITY_DIR = BASE_DIR / "15b_corrected_analysis"
OUT_DIR = BASE_DIR / "17_final_results"

TABLE_DIR = OUT_DIR / "tables"
OUT_DIR.mkdir(exist_ok=True)
TABLE_DIR.mkdir(exist_ok=True)

FINAL_METRICS = FINAL_DIR / "final_model_metrics.csv"
COLD_START = FINAL_DIR / "final_cold_start_metrics.csv"
QUALITY = QUALITY_DIR / "corrected_quality_summary.csv"
PER_USER = QUALITY_DIR / "per_user_corrected_diversity.csv"


def find_col(df, candidates):
    exact = {str(c).strip().lower(): c for c in df.columns}

    for c in candidates:
        if c.lower() in exact:
            return exact[c.lower()]

    for col in df.columns:
        name = str(col).strip().lower()
        for c in candidates:
            if c.lower() in name:
                return col

    return None


def clean_model(x):
    x = str(x)
    if x.startswith("Hybrid_alpha_"):
        return "Hybrid"
    return x


def pct_series(s):
    return pd.to_numeric(s, errors="coerce") * 100


def read_required(path):
    if not path.exists():
        raise FileNotFoundError(f"File tidak ditemukan:\n{path}")
    return pd.read_csv(path)


def prepare_main_metrics():
    df = read_required(FINAL_METRICS)

    model_col = find_col(df, ["model"])
    k_col = find_col(df, ["k", "cutoff", "top_k"])

    if model_col is None:
        raise ValueError("Kolom model tidak ditemukan.")

    if k_col is None:
        raise ValueError("Kolom cutoff/k tidak ditemukan.")

    df["Model"] = df[model_col].map(clean_model)
    df["K"] = pd.to_numeric(df[k_col], errors="coerce")

    # Ambil hanya cutoff 5 dan 10.
    df = df[df["K"].isin([5, 10])].copy()

    metric_map = {
        "Precision": ["precision_at_k", "precision"],
        "Recall": ["recall_at_k", "recall"],
        "NDCG": ["ndcg_at_k", "ndcg"],
    }

    out = df[["Model", "K"]].copy()

    for label, candidates in metric_map.items():
        col = find_col(df, candidates)
        if col is not None:
            out[f"{label}@K"] = pd.to_numeric(
                df[col], errors="coerce"
            )

    out = out.sort_values(
        ["K", "Model"]
    )

    # Tabel paper: semua metric @10.
    at10 = out[out["K"] == 10].copy()

    rename = {}
    for c in at10.columns:
        if c.endswith("@K"):
            rename[c] = c.replace("@K", "@10")

    at10 = at10.rename(columns=rename)

    at10.to_csv(
        TABLE_DIR / "table_main_performance_at10.csv",
        index=False,
        encoding="utf-8-sig"
    )

    # Tabel paper pendukung: @5 dan @10.
    out.to_csv(
        TABLE_DIR / "table_main_performance_at5_at10.csv",
        index=False,
        encoding="utf-8-sig"
    )

    return out, at10


def prepare_quality():
    quality = read_required(QUALITY)

    model_col = find_col(
        quality,
        ["model"]
    )

    if model_col is None:
        raise ValueError(
            "Kolom model tidak ditemukan pada quality summary."
        )

    quality["Model"] = quality[model_col].map(
        clean_model
    )

    wanted = [
        ("Catalog Coverage", [
            "catalog_coverage",
            "coverage"
        ]),
        ("Novelty@10", [
            "average_novelty_at_10"
        ]),
        ("Diversity@10", [
            "average_diversity_at_10",
            "diversity_at_10"
        ]),
    ]

    cols = ["Model"]

    for label, candidates in wanted:
        col = find_col(
            quality,
            candidates
        )
        if col is not None:
            quality[label] = pd.to_numeric(
                quality[col],
                errors="coerce"
            )
            cols.append(label)

    # Popularity bias biasanya ada sebagai proporsi.
    pop_col = find_col(
        quality,
        [
            "popular_recommendation_share",
            "top_20_popular_share",
            "popularity_bias",
            "popular_share"
        ]
    )

    if pop_col is not None:
        quality["Popularity Bias"] = pd.to_numeric(
            quality[pop_col],
            errors="coerce"
        )
        cols.append("Popularity Bias")

    result = quality[cols].copy()

    # Ubah proporsi ke persen untuk tabel yang mudah dibaca.
    for c in result.columns:
        if c != "Model":
            result[c] = result[c] * 100

    result.to_csv(
        TABLE_DIR / "table_quality_diversity.csv",
        index=False,
        encoding="utf-8-sig"
    )

    return result


def prepare_cold_start():
    cold = read_required(COLD_START)

    model_col = find_col(
        cold,
        ["model"]
    )

    if model_col is None:
        raise ValueError(
            "Kolom model tidak ditemukan pada cold-start metrics."
        )

    cold["Model"] = cold[model_col].map(
        clean_model
    )

    # Fokus pada Hybrid sebagai model final.
    cold = cold[
        cold["Model"] == "Hybrid"
    ].copy()

    if cold.empty:
        raise ValueError(
            "Data cold-start Hybrid tidak ditemukan."
        )

    # Cari K / known interactions.
    k_col = find_col(
        cold,
        [
            "known_interactions",
            "known_interaction",
            "n_known",
            "num_known",
            "cold_start_k",
            "k"
        ]
    )

    if k_col is not None:
        raw = cold[k_col].astype(str)

        numeric = pd.to_numeric(
            cold[k_col],
            errors="coerce"
        )

        extracted = pd.to_numeric(
            raw.str.extract(
                r"(?<!\d)(1|3|5)(?!\d)"
            )[0],
            errors="coerce"
        )

        cold["K"] = (
            numeric.where(
                numeric.isin([1, 3, 5])
            )
            .fillna(extracted)
        )

    else:
        label_col = find_col(
            cold,
            [
                "cold_start",
                "scenario",
                "condition",
                "setting",
                "split"
            ]
        )

        if label_col is None:
            raise ValueError(
                "Kolom K/known interactions tidak ditemukan."
            )

        cold["K"] = pd.to_numeric(
            cold[label_col]
            .astype(str)
            .str.extract(
                r"(?<!\d)(1|3|5)(?!\d)"
            )[0],
            errors="coerce"
        )

    cold = cold[
        cold["K"].isin([1, 3, 5])
    ].copy()

    if set(cold["K"].astype(int)) != {1, 3, 5}:
        raise ValueError(
            "Cold-start tidak lengkap. "
            f"K ditemukan: {sorted(cold['K'].dropna().astype(int).unique())}"
        )

    # Metric columns.
    ndcg_col = find_col(
        cold,
        [
            "ndcg_at_k",
            "ndcg"
        ]
    )

    recall_col = find_col(
        cold,
        [
            "recall_at_k",
            "recall"
        ]
    )

    if ndcg_col is None or recall_col is None:
        raise ValueError(
            "NDCG atau Recall tidak ditemukan pada cold-start."
        )

    result = cold[
        ["K"]
    ].copy()

    result["NDCG"] = pd.to_numeric(
        cold[ndcg_col],
        errors="coerce"
    )

    result["Recall"] = pd.to_numeric(
        cold[recall_col],
        errors="coerce"
    )

    # Jika ada duplikasi per K, rata-ratakan.
    result = (
        result
        .groupby("K", as_index=False)
        [["NDCG", "Recall"]]
        .mean()
        .sort_values("K")
    )

    result["NDCG (%)"] = result["NDCG"] * 100
    result["Recall (%)"] = result["Recall"] * 100

    result = result[
        [
            "K",
            "NDCG (%)",
            "Recall (%)"
        ]
    ]

    result.to_csv(
        TABLE_DIR / "table_cold_start_hybrid.csv",
        index=False,
        encoding="utf-8-sig"
    )

    return result


def create_model_comparison(main):
    at10 = main[
        main["K"] == 10
    ].copy()

    rows = []

    for _, row in at10.iterrows():
        item = {
            "Model": row["Model"]
        }

        for metric in [
            "Precision@K",
            "Recall@K",
            "NDCG@K"
        ]:
            if metric in row.index:
                item[
                    metric.replace("@K", "@10")
                ] = row[metric]

        rows.append(item)

    result = pd.DataFrame(rows)

    result.to_csv(
        TABLE_DIR / "table_model_comparison_final.csv",
        index=False,
        encoding="utf-8-sig"
    )

    return result


def calculate_key_findings(performance, quality, cold):
    lines = []

    lines.append(
        "17 - FINAL RESULTS SUMMARY"
    )
    lines.append("=" * 70)
    lines.append("")

    # --------------------------------------------------------
    # Best model based on NDCG@10.
    # --------------------------------------------------------

    if "NDCG@K" in performance.columns:

        p = performance.dropna(
            subset=["NDCG@K"]
        )

        if not p.empty:

            best = p.loc[
                p["NDCG@K"].idxmax()
            ]

            lines.append(
                f"Best NDCG@10: {best['Model']} "
                f"({best['NDCG@K'] * 100:.2f}%)"
            )

    if "Recall@K" in performance.columns:

        p = performance.dropna(
            subset=["Recall@K"]
        )

        if not p.empty:

            best = p.loc[
                p["Recall@K"].idxmax()
            ]

            lines.append(
                f"Best Recall@10: {best['Model']} "
                f"({best['Recall@K'] * 100:.2f}%)"
            )

    if "Precision@K" in performance.columns:

        p = performance.dropna(
            subset=["Precision@K"]
        )

        if not p.empty:

            best = p.loc[
                p["Precision@K"].idxmax()
            ]

            lines.append(
                f"Best Precision@10: {best['Model']} "
                f"({best['Precision@K'] * 100:.2f}%)"
            )

    lines.append("")

    # --------------------------------------------------------
    # Hybrid vs Item-CF.
    # --------------------------------------------------------

    p = performance.set_index("Model")

    if (
        "Hybrid" in p.index
        and "Item-CF" in p.index
        and "NDCG@K" in p.columns
    ):

        hybrid = p.loc[
            "Hybrid",
            "NDCG@K"
        ]

        item_cf = p.loc[
            "Item-CF",
            "NDCG@K"
        ]

        diff = hybrid - item_cf

        lines.append(
            "Hybrid vs Item-CF (NDCG@10):"
        )

        lines.append(
            f"  Hybrid : {hybrid * 100:.4f}%"
        )

        lines.append(
            f"  Item-CF: {item_cf * 100:.4f}%"
        )

        lines.append(
            f"  Difference: {diff * 100:+.4f} percentage points"
        )

        if abs(diff) < 0.005:
            lines.append(
                "  Interpretation: performa Hybrid sangat dekat "
                "dengan Item-CF."
            )

        lines.append("")

    # --------------------------------------------------------
    # Quality / diversity.
    # --------------------------------------------------------

    if not quality.empty:

        lines.append(
            "QUALITY / DIVERSITY:"
        )

        for _, row in quality.iterrows():

            parts = [
                str(row["Model"])
            ]

            if "Catalog Coverage" in row.index:
                parts.append(
                    f"Coverage={row['Catalog Coverage']:.2f}%"
                )

            if "Novelty@10" in row.index:
                parts.append(
                    f"Novelty@10={row['Novelty@10']:.2f}%"
                )

            if "Popularity Bias" in row.index:
                parts.append(
                    f"Popularity Bias={row['Popularity Bias']:.2f}%"
                )

            lines.append(
                "  " + " | ".join(parts)
            )

        lines.append("")

    # --------------------------------------------------------
    # Cold-start.
    # --------------------------------------------------------

    lines.append(
        "COLD-START HYBRID:"
    )

    for _, row in cold.iterrows():

        lines.append(
            f"  K={int(row['K'])}: "
            f"NDCG={row['NDCG (%)']:.2f}%, "
            f"Recall={row['Recall (%)']:.2f}%"
        )

    first = cold.iloc[0]
    last = cold.iloc[-1]

    if first["NDCG (%)"] != 0:
        ndcg_improvement = (
            (
                last["NDCG (%)"]
                - first["NDCG (%)"]
            )
            / first["NDCG (%)"]
        ) * 100
    else:
        ndcg_improvement = np.nan

    if first["Recall (%)"] != 0:
        recall_improvement = (
            (
                last["Recall (%)"]
                - first["Recall (%)"]
            )
            / first["Recall (%)"]
        ) * 100
    else:
        recall_improvement = np.nan

    lines.append(
        f"  NDCG increase K={int(first['K'])} "
        f"to K={int(last['K'])}: "
        f"{ndcg_improvement:.2f}%"
    )

    lines.append(
        f"  Recall increase K={int(first['K'])} "
        f"to K={int(last['K'])}: "
        f"{recall_improvement:.2f}%"
    )

    lines.append("")
    lines.append(
        "CATATAN INTERPRETASI:"
    )
    lines.append(
        "- Jangan menyimpulkan Hybrid jauh lebih akurat jika "
        "selisih dengan Item-CF sangat kecil."
    )
    lines.append(
        "- Gunakan Coverage, Novelty, Popularity Bias, dan "
        "Cold-Start sebagai bagian dari evaluasi multi-dimensi."
    )
    lines.append(
        "- Cold-start menunjukkan perubahan performa ketika "
        "jumlah interaksi awal pengguna bertambah."
    )
    lines.append("")

    return lines


def main():

    print("=" * 70)
    print("17 - FINALIZE RESULTS & METRICS")
    print("=" * 70)

    print("\nMembaca hasil evaluasi...")
    main, at10 = prepare_main_metrics()

    print(
        f"  Main metric rows: {len(main)}"
    )

    print("\nMembaca quality/diversity...")
    quality = prepare_quality()

    print(
        f"  Quality rows: {len(quality)}"
    )

    print("\nMembaca cold-start...")
    cold = prepare_cold_start()

    print(
        f"  Cold-start K: {cold['K'].astype(int).tolist()}"
    )

    print("\nMembuat tabel perbandingan final...")
    comparison = create_model_comparison(
        main
    )

    summary = calculate_key_findings(
        at10,
        quality,
        cold
    )

    summary_path = (
        OUT_DIR /
        "final_results_summary.txt"
    )

    summary_path.write_text(
        "\n".join(summary),
        encoding="utf-8"
    )

    # README untuk menjelaskan output.
    readme = """17 - FINAL RESULTS

Folder ini berisi tabel final yang siap digunakan untuk:
- Results section
- Discussion
- PPT
- Dokumentasi eksperimen

File:
1. table_main_performance_at10.csv
   Perbandingan Precision@10, Recall@10, dan NDCG@10.

2. table_main_performance_at5_at10.csv
   Perbandingan performa pada cutoff 5 dan 10.

3. table_model_comparison_final.csv
   Tabel ringkas model final.

4. table_quality_diversity.csv
   Coverage, novelty, dan popularity bias jika tersedia.

5. table_cold_start_hybrid.csv
   Performa Hybrid pada K=1, K=3, dan K=5.

6. final_results_summary.txt
   Ringkasan angka dan interpretasi awal.

PENTING:
- Tidak ada model yang dilatih ulang.
- Tidak ada rekomendasi yang dihitung ulang.
- Raw 55M interactions tidak dibaca.
- Hasil berasal dari output eksperimen yang sudah selesai.
"""

    (
        OUT_DIR /
        "README_final_results.txt"
    ).write_text(
        readme,
        encoding="utf-8"
    )

    print("\n" + "=" * 70)
    print("17 SELESAI")
    print("=" * 70)

    print(
        f"Output: {OUT_DIR}"
    )

    print("\nTabel:")
    for p in sorted(TABLE_DIR.glob("*.csv")):
        print(
            f"  - {p.name}"
        )

    print(
        "\nSummary:"
    )
    print(
        f"  - {summary_path.name}"
    )

    print(
        "\nTidak ada training/rekomendasi ulang."
    )


if __name__ == "__main__":
    main()
