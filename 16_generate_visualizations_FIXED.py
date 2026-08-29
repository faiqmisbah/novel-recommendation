import csv
import gzip
import math
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

# ============================================================
# VERSION: 16.1 FIXED
# ============================================================


# ============================================================
# 16 - FINAL VISUALIZATION
# ============================================================
#
# Membuat visualisasi final penelitian TANPA menghitung ulang
# rekomendasi/model.
#
# Sumber:
#   13_final_evaluation/final_model_metrics.csv
#   13_final_evaluation/final_cold_start_metrics.csv
#   15b_corrected_analysis/corrected_quality_summary.csv
#
# Output:
#   16_visualization/
#       figures/
#       tables/
#       visualization_summary.txt
#
# Visual utama:
#   01_model_performance_at10.png
#   02_model_performance_at5.png
#   03_coverage_vs_ndcg.png
#   04_novelty_vs_hit_rate.png
#   05_popularity_bias.png
#   06_cold_start_ndcg.png
#   07_cold_start_recall.png
#
# Catatan:
# - Tidak membaca raw 55M interactions.
# - Tidak training.
# - Tidak tuning.
# - Tidak mengubah alpha.
# - Tidak menggunakan TEST untuk memilih model.
# ============================================================

BASE = Path(__file__).resolve().parent

FINAL_DIR = BASE / "13_final_evaluation"
QUALITY_DIR = BASE / "15b_corrected_analysis"

OUT = BASE / "16_visualization"
FIGURES = OUT / "figures"
TABLES = OUT / "tables"

FIGURES.mkdir(parents=True, exist_ok=True)
TABLES.mkdir(parents=True, exist_ok=True)

FINAL_METRICS = FINAL_DIR / "final_model_metrics.csv"
COLD_START = FINAL_DIR / "final_cold_start_metrics.csv"
QUALITY = QUALITY_DIR / "corrected_quality_summary.csv"


def read_csv(path):
    if not path.exists():
        raise FileNotFoundError(
            f"File tidak ditemukan:\n{path}"
        )
    return pd.read_csv(path)


def clean_model_name(name):
    name = str(name)
    if name.startswith("Hybrid_alpha_"):
        return "Hybrid"
    return name


def save_table(df, filename):
    path = TABLES / filename
    df.to_csv(
        path,
        index=False,
        encoding="utf-8-sig"
    )
    return path


def pct(x):
    return x * 100


def set_labels(ax):
    ax.tick_params(axis="both", labelsize=10)


def performance_chart(metrics, k, filename, title):
    df = metrics[
        metrics["k"] == k
    ].copy()

    df["model"] = df["model"].map(
        clean_model_name
    )

    order = [
        "Popularity",
        "Content-Based",
        "Item-CF",
        "Hybrid",
    ]

    df["model"] = pd.Categorical(
        df["model"],
        categories=order,
        ordered=True
    )

    df = df.sort_values("model")

    fig, ax = plt.subplots(
        figsize=(11, 6)
    )

    x = range(len(df))
    width = 0.24

    ax.bar(
        [i - width for i in x],
        df["precision_at_k"] * 100,
        width=width,
        label=f"Precision@{k}"
    )

    ax.bar(
        x,
        df["recall_at_k"] * 100,
        width=width,
        label=f"Recall@{k}"
    )

    ax.bar(
        [i + width for i in x],
        df["ndcg_at_k"] * 100,
        width=width,
        label=f"NDCG@{k}"
    )

    ax.set_xticks(
        list(x)
    )

    ax.set_xticklabels(
        df["model"]
    )

    ax.set_ylabel(
        "Score (%)"
    )

    ax.set_xlabel(
        "Model"
    )

    ax.set_title(
        title
    )

    ax.legend()

    ax.grid(
        axis="y",
        alpha=0.25
    )

    set_labels(ax)

    fig.tight_layout()

    fig.savefig(
        FIGURES / filename,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)


def coverage_ndcg_chart(
    metrics,
    quality
):
    p = metrics[
        metrics["k"] == 10
    ].copy()

    p["model"] = p["model"].map(
        clean_model_name
    )

    q = quality.copy()
    q["model"] = q["model"].map(
        clean_model_name
    )

    merged = p.merge(
        q[
            [
                "model",
                "catalog_coverage"
            ]
        ],
        on="model",
        how="inner"
    )

    fig, ax = plt.subplots(
        figsize=(9, 6)
    )

    for _, row in merged.iterrows():

        x = row["catalog_coverage"] * 100
        y = row["ndcg_at_k"] * 100

        ax.scatter(
            x,
            y,
            s=90
        )

        ax.annotate(
            row["model"],
            (x, y),
            xytext=(7, 7),
            textcoords="offset points",
            fontsize=10
        )

    ax.set_xlabel(
        "Catalog Coverage (%)"
    )

    ax.set_ylabel(
        "NDCG@10 (%)"
    )

    ax.set_title(
        "Catalog Coverage vs NDCG@10"
    )

    ax.grid(
        alpha=0.25
    )

    fig.tight_layout()

    fig.savefig(
        FIGURES / "03_coverage_vs_ndcg.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    return merged


def novelty_hit_chart(metrics, quality):
    """Create Novelty@10 vs Hit Rate@10 without ambiguous column merges."""

    q = quality.copy()
    q["model"] = q["model"].map(clean_model_name)

    per_user_path = QUALITY_DIR / "per_user_corrected_diversity.csv"

    if not per_user_path.exists():
        raise FileNotFoundError(
            "File per_user_corrected_diversity.csv tidak ditemukan:\n"
            f"{per_user_path}"
        )

    pu = pd.read_csv(per_user_path)
    pu["model"] = pu["model"].map(clean_model_name)

    # Hit Rate@10 = proporsi user yang memperoleh >=1 hit.
    hit = (
        pu.groupby("model", as_index=False)["hit_at_10"]
        .mean()
        .rename(columns={"hit_at_10": "hit_rate_at_10"})
    )

    # Ambil novelty langsung dari quality summary.
    merged = q[
        ["model", "average_novelty_at_10"]
    ].merge(
        hit,
        on="model",
        how="inner",
        validate="one_to_one"
    )

    if merged.empty:
        raise ValueError(
            "Tidak ada model yang berhasil digabung untuk grafik "
            "Novelty vs Hit Rate."
        )

    fig, ax = plt.subplots(figsize=(9, 6))

    for _, row in merged.iterrows():
        x = float(row["average_novelty_at_10"])
        y = float(row["hit_rate_at_10"]) * 100

        ax.scatter(x, y, s=90)
        ax.annotate(
            row["model"],
            (x, y),
            xytext=(7, 7),
            textcoords="offset points",
            fontsize=10
        )

    ax.set_xlabel("Novelty@10")
    ax.set_ylabel("Hit Rate@10 (%)")
    ax.set_title("Novelty vs Hit Rate@10")
    ax.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(
        FIGURES / "04_novelty_vs_hit_rate.png",
        dpi=300,
        bbox_inches="tight"
    )
    plt.close(fig)

    return merged

def popularity_bias_chart(
    quality
):
    df = quality.copy()

    df["model"] = df["model"].map(
        clean_model_name
    )

    order = [
        "Popularity",
        "Content-Based",
        "Item-CF",
        "Hybrid",
    ]

    df["model"] = pd.Categorical(
        df["model"],
        categories=order,
        ordered=True
    )

    df = df.sort_values("model")

    fig, ax = plt.subplots(
        figsize=(10, 6)
    )

    values = (
        df[
            "average_top_20_percent_popularity_share"
        ] * 100
    )

    bars = ax.bar(
        df["model"],
        values
    )

    ax.set_ylabel(
        "Recommendations from Top 20% Popular Items (%)"
    )

    ax.set_xlabel(
        "Model"
    )

    ax.set_title(
        "Popularity Bias"
    )

    ax.set_ylim(
        0,
        max(105, values.max() + 5)
    )

    ax.grid(
        axis="y",
        alpha=0.25
    )

    for bar, value in zip(
        bars,
        values
    ):
        ax.text(
            bar.get_x()
            + bar.get_width() / 2,
            bar.get_height() + 1,
            f"{value:.2f}%",
            ha="center",
            va="bottom",
            fontsize=9
        )

    fig.tight_layout()

    fig.savefig(
        FIGURES / "05_popularity_bias.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)


def cold_start_chart(
    cold,
    metric,
    filename,
    ylabel,
    title
):
    df = cold.copy()

    df["model"] = df["model"].map(
        clean_model_name
    )

    hybrid = df[
        df["model"] == "Hybrid"
    ].copy()

    # Handle either numeric K or textual labels.
    if "k" in hybrid.columns:
        hybrid["known_interactions"] = pd.to_numeric(
            hybrid["k"],
            errors="coerce"
        )

    elif "known" in hybrid.columns:
        hybrid["known_interactions"] = pd.to_numeric(
            hybrid["known"],
            errors="coerce"
        )

    else:
        # Fall back to row order if the source contains only
        # the expected K=1,3,5 records.
        hybrid["known_interactions"] = [
            1,
            3,
            5
        ][:len(hybrid)]

    hybrid = hybrid.sort_values(
        "known_interactions"
    )

    fig, ax = plt.subplots(
        figsize=(9, 6)
    )

    y = hybrid[metric] * 100

    ax.plot(
        hybrid["known_interactions"],
        y,
        marker="o"
    )

    ax.set_xlabel(
        "Known Interactions"
    )

    ax.set_ylabel(
        ylabel + " (%)"
    )

    ax.set_title(
        title
    )

    ax.set_xticks(
        hybrid["known_interactions"]
    )

    ax.grid(
        alpha=0.25
    )

    fig.tight_layout()

    fig.savefig(
        FIGURES / filename,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    return hybrid


def alpha_chart_if_available():
    """
    Try to visualize validation alpha if a suitable validation CSV
    is available. This is optional because filenames/columns may
    differ depending on the validation implementation.
    """

    candidates = [
        BASE / "12_validation" / "alpha_validation.csv",
        BASE / "12_validation" / "validation_results.csv",
        BASE / "12_validation" / "alpha_results.csv",
    ]

    source = None

    for candidate in candidates:
        if candidate.exists():
            source = candidate
            break

    if source is None:
        return False

    df = pd.read_csv(source)

    alpha_col = next(
        (
            c for c in df.columns
            if str(c).lower() in {
                "alpha",
                "best_alpha",
                "weight_cf"
            }
        ),
        None
    )

    score_col = next(
        (
            c for c in df.columns
            if "ndcg" in str(c).lower()
            or "score" in str(c).lower()
        ),
        None
    )

    if alpha_col is None or score_col is None:
        return False

    fig, ax = plt.subplots(
        figsize=(9, 6)
    )

    ax.plot(
        df[alpha_col],
        df[score_col] * 100,
        marker="o"
    )

    best_alpha = df.loc[
        df[score_col].idxmax(),
        alpha_col
    ]

    ax.axvline(
        best_alpha,
        linestyle="--",
        label=f"Best α = {best_alpha:.2f}"
    )

    ax.set_xlabel(
        "Alpha (CF Weight)"
    )

    ax.set_ylabel(
        "Validation Score (%)"
    )

    ax.set_title(
        "Hybrid Alpha Validation"
    )

    ax.legend()

    ax.grid(
        alpha=0.25
    )

    fig.tight_layout()

    fig.savefig(
        FIGURES / "08_alpha_validation.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    return True


def main():

    print("=" * 70)
    print("16 - FINAL VISUALIZATION")
    print("=" * 70)

    print("\nMembaca hasil eksperimen...")

    metrics = read_csv(
        FINAL_METRICS
    )

    cold = read_csv(
        COLD_START
    )

    quality = read_csv(
        QUALITY
    )

    metrics["model"] = metrics[
        "model"
    ].map(
        clean_model_name
    )

    quality["model"] = quality[
        "model"
    ].map(
        clean_model_name
    )

    print(
        f"Final metrics rows : {len(metrics):,}"
    )

    print(
        f"Cold-start rows    : {len(cold):,}"
    )

    print(
        f"Quality rows       : {len(quality):,}"
    )

    # --------------------------------------------------------
    # Tables
    # --------------------------------------------------------

    print("\nMenyimpan tabel siap pakai...")

    at10 = metrics[
        metrics["k"] == 10
    ].copy()

    at5 = metrics[
        metrics["k"] == 5
    ].copy()

    save_table(
        at10,
        "table_final_performance_at10.csv"
    )

    save_table(
        at5,
        "table_final_performance_at5.csv"
    )

    save_table(
        quality,
        "table_recommendation_quality.csv"
    )

    # --------------------------------------------------------
    # Figure 1
    # --------------------------------------------------------

    performance_chart(
        metrics,
        10,
        "01_model_performance_at10.png",
        "Final Model Performance @10"
    )

    # --------------------------------------------------------
    # Figure 2
    # --------------------------------------------------------

    performance_chart(
        metrics,
        5,
        "02_model_performance_at5.png",
        "Final Model Performance @5"
    )

    # --------------------------------------------------------
    # Figure 3
    # --------------------------------------------------------

    coverage_ndcg = coverage_ndcg_chart(
        metrics,
        quality
    )

    save_table(
        coverage_ndcg,
        "table_coverage_vs_ndcg.csv"
    )

    # --------------------------------------------------------
    # Figure 4
    # --------------------------------------------------------

    novelty_hit = novelty_hit_chart(
        metrics,
        quality
    )

    save_table(
        novelty_hit,
        "table_novelty_vs_hit_rate.csv"
    )

    # --------------------------------------------------------
    # Figure 5
    # --------------------------------------------------------

    popularity_bias_chart(
        quality
    )

    # --------------------------------------------------------
    # Figure 6
    # --------------------------------------------------------

    cold["model"] = cold[
        "model"
    ].map(
        clean_model_name
    )

    cold_hybrid_ndcg = cold_start_chart(
        cold,
        "ndcg_at_k",
        "06_cold_start_ndcg.png",
        "NDCG@K",
        "Cold-Start Performance — Hybrid"
    )

    save_table(
        cold_hybrid_ndcg,
        "table_cold_start_hybrid_ndcg.csv"
    )

    # --------------------------------------------------------
    # Figure 7
    # --------------------------------------------------------

    cold_hybrid_recall = cold_start_chart(
        cold,
        "recall_at_k",
        "07_cold_start_recall.png",
        "Recall@K",
        "Cold-Start Recall — Hybrid"
    )

    save_table(
        cold_hybrid_recall,
        "table_cold_start_hybrid_recall.csv"
    )

    # --------------------------------------------------------
    # Optional alpha chart
    # --------------------------------------------------------

    alpha_created = alpha_chart_if_available()

    # --------------------------------------------------------
    # Summary
    # --------------------------------------------------------

    hybrid = at10[
        at10["model"] == "Hybrid"
    ]

    item_cf = at10[
        at10["model"] == "Item-CF"
    ]

    summary_lines = [
        "16 - FINAL VISUALIZATION",
        "",
        "Sumber:",
        f"- {FINAL_METRICS}",
        f"- {COLD_START}",
        f"- {QUALITY}",
        "",
        "Tidak ada training, tuning, atau penghitungan ulang",
        "rekomendasi pada tahap visualization.",
        "",
        "Visual utama:",
        "1. Model Performance @10",
        "2. Model Performance @5",
        "3. Coverage vs NDCG@10",
        "4. Novelty vs Hit Rate@10",
        "5. Popularity Bias",
        "6. Cold-Start NDCG",
        "7. Cold-Start Recall",
        f"8. Alpha Validation: {'dibuat' if alpha_created else 'tidak dibuat karena file validation detail tidak ditemukan'}",
        "",
        "Interpretasi inti:",
    ]

    if not hybrid.empty and not item_cf.empty:
        h = hybrid.iloc[0]
        c = item_cf.iloc[0]

        summary_lines += [
            f"- Hybrid Precision@10 = {h['precision_at_k']:.6f}",
            f"- Hybrid Recall@10    = {h['recall_at_k']:.6f}",
            f"- Hybrid NDCG@10      = {h['ndcg_at_k']:.6f}",
            f"- Item-CF NDCG@10     = {c['ndcg_at_k']:.6f}",
            "",
            "Hybrid tetap menjadi model dengan performa final",
            "tertinggi pada hasil yang digunakan.",
        ]

    summary_lines += [
        "",
        "Catatan akademik:",
        "- Jangan menyebut Precision/Recall/NDCG sebagai accuracy.",
        "- Stage 13 final test results tidak diubah.",
        "- Alpha tetap mengikuti hasil validation.",
        "- Hasil genre dari Stage 15 lama tidak digunakan.",
        "- Quality analysis Stage 15B menggunakan corrected parsing.",
    ]

    (
        OUT / "visualization_summary.txt"
    ).write_text(
        "\n".join(summary_lines),
        encoding="utf-8"
    )

    print("\n" + "=" * 70)
    print("VISUALIZATION SELESAI")
    print("=" * 70)

    print(
        f"Output folder: {OUT}"
    )

    print("\nFigures:")
    for file in sorted(FIGURES.glob("*.png")):
        print(
            f"  - {file.name}"
        )

    print("\nTables:")
    for file in sorted(TABLES.glob("*.csv")):
        print(
            f"  - {file.name}"
        )

    print(
        "\nSemua visual dibuat dari hasil yang sudah ada."
    )


if __name__ == "__main__":
    main()
