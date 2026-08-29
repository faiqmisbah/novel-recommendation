from pathlib import Path
import pandas as pd
import numpy as np

# ============================================================
# 18 - FINAL MODEL SELECTION
# ============================================================
# Menentukan model final berdasarkan hasil evaluasi yang SUDAH ada.
#
# Tidak:
# - training ulang
# - menghitung rekomendasi ulang
# - membaca raw 55M interactions
#
# Input:
#   17_final_results/tables/
#
# Output:
#   18_model_selection/
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
INPUT_DIR = BASE_DIR / "17_final_results" / "tables"
OUT_DIR = BASE_DIR / "18_model_selection"

OUT_DIR.mkdir(exist_ok=True)


def read_csv(name):
    path = INPUT_DIR / name
    if not path.exists():
        raise FileNotFoundError(f"File tidak ditemukan:\n{path}")
    return pd.read_csv(path)


def find_col(df, candidates):
    lower = {
        str(c).strip().lower(): c
        for c in df.columns
    }

    for c in candidates:
        if c.lower() in lower:
            return lower[c.lower()]

    for col in df.columns:
        name = str(col).strip().lower()
        for c in candidates:
            if c.lower() in name:
                return col

    return None


def main():
    print("=" * 70)
    print("18 - FINAL MODEL SELECTION")
    print("=" * 70)

    print("\nMembaca hasil final...")
    performance = read_csv(
        "table_main_performance_at10.csv"
    )
    quality = read_csv(
        "table_quality_diversity.csv"
    )
    cold = read_csv(
        "table_cold_start_hybrid.csv"
    )

    print(
        f"Performance rows : {len(performance)}"
    )
    print(
        f"Quality rows     : {len(quality)}"
    )
    print(
        f"Cold-start rows  : {len(cold)}"
    )

    # --------------------------------------------------------
    # 1. PERFORMANCE
    # --------------------------------------------------------

    model_col = find_col(
        performance,
        ["model"]
    )

    if model_col is None:
        raise ValueError(
            "Kolom Model tidak ditemukan."
        )

    performance["Model"] = (
        performance[model_col]
        .astype(str)
    )

    metric_cols = {
        "Precision@10": find_col(
            performance,
            ["precision@10"]
        ),
        "Recall@10": find_col(
            performance,
            ["recall@10"]
        ),
        "NDCG@10": find_col(
            performance,
            ["ndcg@10"]
        ),
    }

    for label, col in metric_cols.items():
        if col is not None:
            performance[label] = pd.to_numeric(
                performance[col],
                errors="coerce"
            )

    # --------------------------------------------------------
    # 2. NORMALIZED PERFORMANCE SCORE
    # --------------------------------------------------------
    # Equal-weight ranking score:
    # Precision@10 + Recall@10 + NDCG@10
    #
    # Ini bukan metrik penelitian baru.
    # Hanya alat bantu transparan untuk melihat posisi model.
    # --------------------------------------------------------

    score_cols = [
        c for c in [
            "Precision@10",
            "Recall@10",
            "NDCG@10"
        ]
        if c in performance.columns
    ]

    for c in score_cols:
        performance[
            f"{c}_normalized"
        ] = (
            performance[c]
            / performance[c].max()
        )

    norm_cols = [
        f"{c}_normalized"
        for c in score_cols
    ]

    performance["Performance Score"] = (
        performance[norm_cols]
        .mean(axis=1)
    )

    performance["Performance Rank"] = (
        performance["Performance Score"]
        .rank(
            ascending=False,
            method="min"
        )
        .astype(int)
    )

    # --------------------------------------------------------
    # 3. QUALITY
    # --------------------------------------------------------

    q_model = find_col(
        quality,
        ["model"]
    )

    if q_model is None:
        raise ValueError(
            "Kolom Model pada quality tidak ditemukan."
        )

    quality["Model"] = (
        quality[q_model]
        .astype(str)
    )

    for c in quality.columns:
        if c != "Model":
            quality[c] = pd.to_numeric(
                quality[c],
                errors="coerce"
            )

    # --------------------------------------------------------
    # 4. MERGE
    # --------------------------------------------------------

    final = performance[
        [
            "Model",
            *score_cols,
            "Performance Score",
            "Performance Rank"
        ]
    ].copy()

    quality_keep = [
        c for c in quality.columns
        if c != "Model"
    ]

    if quality_keep:
        final = final.merge(
            quality[
                ["Model"] + quality_keep
            ],
            on="Model",
            how="left"
        )

    final = final.sort_values(
        "Performance Rank"
    )

    final.to_csv(
        OUT_DIR / "model_selection_comparison.csv",
        index=False,
        encoding="utf-8-sig"
    )

    # --------------------------------------------------------
    # 5. DETERMINE BEST PERFORMANCE MODEL
    # --------------------------------------------------------

    best_row = final.iloc[0]
    best_model = best_row["Model"]

    # --------------------------------------------------------
    # 6. HYBRID COLD-START SUMMARY
    # --------------------------------------------------------

    cold_out = cold.copy()

    k_col = find_col(
        cold_out,
        ["k"]
    )

    if k_col is not None:
        cold_out["K"] = pd.to_numeric(
            cold_out[k_col],
            errors="coerce"
        )

    cold_out.to_csv(
        OUT_DIR / "hybrid_cold_start_final.csv",
        index=False,
        encoding="utf-8-sig"
    )

    # --------------------------------------------------------
    # 7. MODEL DECISION
    # --------------------------------------------------------

    decision = []

    decision.append(
        "18 - FINAL MODEL SELECTION"
    )
    decision.append(
        "=" * 70
    )
    decision.append("")

    decision.append(
        "BEST OVERALL PERFORMANCE MODEL"
    )
    decision.append(
        f"Model: {best_model}"
    )
    decision.append(
        f"Performance Score: "
        f"{best_row['Performance Score']:.6f}"
    )
    decision.append(
        f"Rank: {int(best_row['Performance Rank'])}"
    )
    decision.append("")

    decision.append(
        "PERFORMANCE COMPARISON"
    )

    for _, row in final.iterrows():
        parts = [
            f"{row['Model']}: "
            f"Score={row['Performance Score']:.6f}"
        ]

        for metric in [
            "Precision@10",
            "Recall@10",
            "NDCG@10"
        ]:
            if metric in row.index:
                value = row[metric]
                if pd.notna(value):
                    parts.append(
                        f"{metric}={value * 100:.2f}%"
                    )

        decision.append(
            "  " + " | ".join(parts)
        )

    decision.append("")

    # --------------------------------------------------------
    # 8. HYBRID VS ITEM-CF
    # --------------------------------------------------------

    lookup = final.set_index("Model")

    if (
        "Hybrid" in lookup.index
        and "Item-CF" in lookup.index
    ):

        decision.append(
            "HYBRID VS ITEM-CF"
        )

        for metric in [
            "Precision@10",
            "Recall@10",
            "NDCG@10"
        ]:

            if metric in lookup.columns:

                h = lookup.loc[
                    "Hybrid",
                    metric
                ]

                i = lookup.loc[
                    "Item-CF",
                    metric
                ]

                if pd.notna(h) and pd.notna(i):

                    diff = (
                        h - i
                    ) * 100

                    decision.append(
                        f"  {metric}: "
                        f"Hybrid={h * 100:.4f}%, "
                        f"Item-CF={i * 100:.4f}%, "
                        f"Δ={diff:+.4f} pp"
                    )

        decision.append("")

    # --------------------------------------------------------
    # 9. COLD START
    # --------------------------------------------------------

    decision.append(
        "HYBRID COLD-START"
    )

    for _, row in cold_out.iterrows():

        values = []

        if "K" in row.index:
            values.append(
                f"K={int(row['K'])}"
            )

        for c in [
            "NDCG (%)",
            "Recall (%)"
        ]:
            if c in row.index:
                values.append(
                    f"{c}={row[c]:.2f}%"
                )

        if values:
            decision.append(
                "  " + " | ".join(values)
            )

    decision.append("")

    decision.append(
        "KEPUTUSAN PENELITIAN"
    )
    decision.append(
        f"- Model dengan performance score tertinggi: "
        f"{best_model}."
    )
    decision.append(
        "- Pemilihan model final tetap perlu mempertimbangkan "
        "quality/diversity dan cold-start, bukan hanya satu metrik."
    )
    decision.append(
        "- Jika Hybrid sangat dekat dengan Item-CF, "
        "jangan mengklaim peningkatan akurasi yang besar."
    )
    decision.append(
        "- Untuk prototype/deployment, gunakan model final "
        "yang sudah dipilih dan hasil eksperimen yang tersedia."
    )

    summary_path = (
        OUT_DIR /
        "final_model_decision.txt"
    )

    summary_path.write_text(
        "\n".join(decision),
        encoding="utf-8"
    )

    # --------------------------------------------------------
    # README
    # --------------------------------------------------------

    readme = """18 - FINAL MODEL SELECTION

Tujuan:
Menetapkan model yang akan digunakan sebagai model final
untuk prototype/deployment berdasarkan hasil eksperimen
yang sudah selesai.

Input berasal dari:
17_final_results/tables/

Tidak ada:
- training ulang
- perhitungan rekomendasi ulang
- pembacaan raw 55M interactions

Output:
1. model_selection_comparison.csv
   Perbandingan performa dan quality antar model.

2. hybrid_cold_start_final.csv
   Ringkasan performa Hybrid pada cold-start K=1,3,5.

3. final_model_decision.txt
   Keputusan model dan interpretasi angka.

Catatan:
Performance Score adalah skor bantu dengan bobot sama
untuk Precision@10, Recall@10, dan NDCG@10 setelah
dinormalisasi terhadap nilai maksimum masing-masing.
Skor ini bukan pengganti metrik penelitian.
"""

    (
        OUT_DIR /
        "README_model_selection.txt"
    ).write_text(
        readme,
        encoding="utf-8"
    )

    print("\n" + "=" * 70)
    print("18 SELESAI")
    print("=" * 70)
    print(
        f"Model terbaik berdasarkan performance score: "
        f"{best_model}"
    )
    print(
        f"Output folder: {OUT_DIR}"
    )

    print("\nFiles:")
    for p in sorted(OUT_DIR.iterdir()):
        if p.is_file():
            print(
                f"  - {p.name}"
            )

    print(
        "\nTidak ada training/rekomendasi ulang."
    )


if __name__ == "__main__":
    main()
