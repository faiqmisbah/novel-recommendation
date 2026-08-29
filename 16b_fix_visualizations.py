from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# 16B - FIX FINAL VISUALIZATIONS
# ============================================================
#
# Tujuan:
# 1. Memperbaiki label yang bertumpuk pada:
#      - Coverage vs NDCG@10
#      - Novelty vs Hit Rate@10
#
# 2. Memperbaiki grafik cold-start:
#      - menampilkan K=1, K=3, K=5
#      - TIDAK memakai kolom "k" secara membabi buta
#      - mencoba mengenali kolom cold-start secara otomatis
#
# 3. Tidak training.
# 4. Tidak menghitung rekomendasi ulang.
# 5. Tidak membaca raw 55M interactions.
#
# Output:
#   16_visualization/
#       figures/
#          03b_coverage_vs_ndcg_fixed.png
#          04b_novelty_vs_hit_rate_fixed.png
#          06b_cold_start_ndcg_fixed.png
#          07b_cold_start_recall_fixed.png
#          06c_cold_start_summary.png
#       tables/
#          table_cold_start_hybrid_fixed.csv
#       visualization_fix_summary.txt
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
PER_USER = QUALITY_DIR / "per_user_corrected_diversity.csv"


def clean_model_name(name):
    name = str(name)
    if name.startswith("Hybrid_alpha_"):
        return "Hybrid"
    return name


def require_file(path):
    if not path.exists():
        raise FileNotFoundError(
            f"File tidak ditemukan:\n{path}"
        )


def find_column(df, candidates):
    lower_map = {
        str(c).strip().lower(): c
        for c in df.columns
    }

    for candidate in candidates:
        key = candidate.lower()
        if key in lower_map:
            return lower_map[key]

    # Partial matching
    for c in df.columns:
        cl = str(c).strip().lower()
        for candidate in candidates:
            if candidate.lower() in cl:
                return c

    return None


# ------------------------------------------------------------
# 1. Coverage vs NDCG@10
# ------------------------------------------------------------

def fix_coverage_vs_ndcg():

    metrics = pd.read_csv(FINAL_METRICS)
    quality = pd.read_csv(QUALITY)

    metrics["model"] = metrics["model"].map(
        clean_model_name
    )

    quality["model"] = quality["model"].map(
        clean_model_name
    )

    k_col = find_column(
        metrics,
        ["k"]
    )

    if k_col is None:
        raise ValueError(
            "Kolom k tidak ditemukan pada final_model_metrics.csv"
        )

    metrics[k_col] = pd.to_numeric(
        metrics[k_col],
        errors="coerce"
    )

    p = metrics[
        metrics[k_col] == 10
    ].copy()

    coverage_col = find_column(
        quality,
        [
            "catalog_coverage",
            "coverage"
        ]
    )

    if coverage_col is None:
        raise ValueError(
            "Kolom catalog_coverage/coverage tidak ditemukan."
        )

    ndcg_col = find_column(
        p,
        [
            "ndcg_at_k",
            "ndcg"
        ]
    )

    if ndcg_col is None:
        raise ValueError(
            "Kolom NDCG tidak ditemukan."
        )

    merged = p[
        ["model", ndcg_col]
    ].merge(
        quality[
            ["model", coverage_col]
        ],
        on="model",
        how="inner",
        validate="one_to_one"
    )

    merged["coverage_pct"] = (
        pd.to_numeric(
            merged[coverage_col],
            errors="coerce"
        ) * 100
    )

    merged["ndcg_pct"] = (
        pd.to_numeric(
            merged[ndcg_col],
            errors="coerce"
        ) * 100
    )

    # Offset berbeda untuk menghindari label overlap.
    offsets = {
        "Popularity": (8, 8),
        "Content-Based": (8, -18),
        "Item-CF": (10, 10),
        "Hybrid": (10, -20),
    }

    fig, ax = plt.subplots(
        figsize=(10, 6.5)
    )

    for _, row in merged.iterrows():

        x = row["coverage_pct"]
        y = row["ndcg_pct"]
        model = row["model"]

        ax.scatter(
            x,
            y,
            s=120
        )

        dx, dy = offsets.get(
            model,
            (8, 8)
        )

        ax.annotate(
            model,
            (x, y),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=10,
            bbox=dict(
                boxstyle="round,pad=0.25",
                alpha=0.75
            )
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
        FIGURES / "03b_coverage_vs_ndcg_fixed.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    merged.to_csv(
        TABLES / "table_coverage_vs_ndcg_fixed.csv",
        index=False,
        encoding="utf-8-sig"
    )

    return merged


# ------------------------------------------------------------
# 2. Novelty vs Hit Rate@10
# ------------------------------------------------------------

def fix_novelty_vs_hit_rate():

    quality = pd.read_csv(QUALITY)
    quality["model"] = quality["model"].map(
        clean_model_name
    )

    require_file(PER_USER)

    per_user = pd.read_csv(
        PER_USER
    )

    per_user["model"] = per_user[
        "model"
    ].map(
        clean_model_name
    )

    hit_col = find_column(
        per_user,
        [
            "hit_at_10"
        ]
    )

    novelty_col = find_column(
        quality,
        [
            "average_novelty_at_10"
        ]
    )

    if hit_col is None:
        raise ValueError(
            "Kolom hit_at_10 tidak ditemukan pada "
            "per_user_corrected_diversity.csv"
        )

    if novelty_col is None:
        raise ValueError(
            "Kolom average_novelty_at_10 tidak ditemukan "
            "pada corrected_quality_summary.csv"
        )

    hit = (
        per_user.groupby(
            "model",
            as_index=False
        )[hit_col]
        .mean()
        .rename(
            columns={
                hit_col: "hit_rate_at_10"
            }
        )
    )

    merged = quality[
        [
            "model",
            novelty_col
        ]
    ].merge(
        hit,
        on="model",
        how="inner",
        validate="one_to_one"
    )

    merged["hit_rate_pct"] = (
        pd.to_numeric(
            merged["hit_rate_at_10"],
            errors="coerce"
        ) * 100
    )

    offsets = {
        "Popularity": (8, 8),
        "Content-Based": (8, -18),
        "Item-CF": (10, 10),
        "Hybrid": (10, -20),
    }

    fig, ax = plt.subplots(
        figsize=(10, 6.5)
    )

    for _, row in merged.iterrows():

        x = row[novelty_col]
        y = row["hit_rate_pct"]
        model = row["model"]

        ax.scatter(
            x,
            y,
            s=120
        )

        dx, dy = offsets.get(
            model,
            (8, 8)
        )

        ax.annotate(
            model,
            (x, y),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=10,
            bbox=dict(
                boxstyle="round,pad=0.25",
                alpha=0.75
            )
        )

    ax.set_xlabel(
        "Novelty@10"
    )

    ax.set_ylabel(
        "Hit Rate@10 (%)"
    )

    ax.set_title(
        "Novelty vs Hit Rate@10"
    )

    ax.grid(
        alpha=0.25
    )

    fig.tight_layout()

    fig.savefig(
        FIGURES / "04b_novelty_vs_hit_rate_fixed.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    merged.to_csv(
        TABLES / "table_novelty_vs_hit_rate_fixed.csv",
        index=False,
        encoding="utf-8-sig"
    )

    return merged


# ------------------------------------------------------------
# 3. Cold-start parsing
# ------------------------------------------------------------

def detect_cold_start_columns(df):

    print("\nKolom cold-start yang tersedia:")

    for col in df.columns:
        print(
            f"  - {col}"
        )

    # Kandidat untuk K / known interactions.
    known_col = find_column(
        df,
        [
            "known_interactions",
            "known_interaction",
            "n_known",
            "num_known",
            "known",
            "cold_start_k",
            "k_known",
            "k"
        ]
    )

    # Beberapa file menyimpan label seperti "K=1", "K=3", "K=5".
    label_col = find_column(
        df,
        [
            "cold_start",
            "cold_start_type",
            "scenario",
            "setting",
            "split",
            "condition"
        ]
    )

    return known_col, label_col


def normalize_cold_start_k(df):

    known_col, label_col = detect_cold_start_columns(
        df
    )

    result = df.copy()

    # --------------------------------------------------------
    # A. Jika ada kolom known interactions yang valid.
    # --------------------------------------------------------

    if known_col is not None:

        raw = result[known_col].astype(str)

        extracted = pd.to_numeric(
            raw.str.extract(
                r"(?<!\d)(1|3|5)(?!\d)"
            )[0],
            errors="coerce"
        )

        numeric = pd.to_numeric(
            result[known_col],
            errors="coerce"
        )

        # Prefer numeric jika nilainya 1,3,5.
        numeric_valid = numeric.where(
            numeric.isin([1, 3, 5])
        )

        result["cold_start_k"] = (
            numeric_valid
            .fillna(extracted)
        )

    # --------------------------------------------------------
    # B. Jika label K berada di kolom tekstual.
    # --------------------------------------------------------

    elif label_col is not None:

        raw = result[
            label_col
        ].astype(str)

        result["cold_start_k"] = pd.to_numeric(
            raw.str.extract(
                r"(?<!\d)(1|3|5)(?!\d)"
            )[0],
            errors="coerce"
        )

    else:
        result["cold_start_k"] = pd.NA

    # --------------------------------------------------------
    # C. Jangan pernah menebak K berdasarkan row order.
    # --------------------------------------------------------

    result["cold_start_k"] = pd.to_numeric(
        result["cold_start_k"],
        errors="coerce"
    )

    valid = result[
        result["cold_start_k"].isin(
            [1, 3, 5]
        )
    ].copy()

    return valid


# ------------------------------------------------------------
# 4. Cold-start Hybrid
# ------------------------------------------------------------

def prepare_cold_start_hybrid():

    cold = pd.read_csv(
        COLD_START
    )

    cold["model"] = cold[
        "model"
    ].map(
        clean_model_name
    )

    print(
        f"\nTotal cold-start rows: {len(cold):,}"
    )

    hybrid = cold[
        cold["model"] == "Hybrid"
    ].copy()

    if hybrid.empty:
        raise ValueError(
            "Model Hybrid tidak ditemukan pada "
            "final_cold_start_metrics.csv"
        )

    normalized = normalize_cold_start_k(
        hybrid
    )

    if normalized.empty:

        print(
            "\nGAGAL mengenali K=1,3,5 secara otomatis."
        )

        print(
            "Script TIDAK membuat grafik cold-start "
            "agar tidak menghasilkan grafik yang salah."
        )

        raise ValueError(
            "Kolom/label cold-start tidak dapat dipetakan "
            "ke K=1, K=3, K=5 secara aman."
        )

    # Jika ada lebih dari satu baris per K (misalnya beberapa
    # cutoff seperti @5 dan @10), jangan langsung menggabungkan.
    # Ambil hanya K yang tersedia dan, bila ada kolom k cutoff,
    # prioritaskan cutoff 10.
    cutoff_col = find_column(
        normalized,
        [
            "cutoff",
            "recommendation_k",
            "top_k",
            "n_recommendations"
        ]
    )

    if cutoff_col is not None:

        cutoff_num = pd.to_numeric(
            normalized[cutoff_col],
            errors="coerce"
        )

        if cutoff_num.eq(10).any():

            normalized = normalized[
                cutoff_num == 10
            ].copy()

    # Pastikan satu baris per cold-start K.
    duplicates = (
        normalized
        .groupby("cold_start_k")
        .size()
    )

    if (duplicates > 1).any():

        # Jika masih ada duplikasi, rata-ratakan metric per K.
        metric_cols = []

        for candidate in [
            "precision_at_k",
            "recall_at_k",
            "ndcg_at_k",
            "precision",
            "recall",
            "ndcg"
        ]:
            if candidate in normalized.columns:
                metric_cols.append(candidate)

        if not metric_cols:
            raise ValueError(
                "Terdapat lebih dari satu baris per K, "
                "tetapi kolom metric tidak dikenali."
            )

        normalized = (
            normalized
            .groupby(
                "cold_start_k",
                as_index=False
            )[metric_cols]
            .mean()
        )

    normalized = normalized.sort_values(
        "cold_start_k"
    )

    return normalized


def get_metric_col(df, names):

    col = find_column(
        df,
        names
    )

    if col is None:
        raise ValueError(
            "Kolom metric tidak ditemukan. "
            f"Kandidat: {names}"
        )

    return col


def plot_cold_start(
    df,
    metric_names,
    filename,
    ylabel,
    title
):

    metric_col = get_metric_col(
        df,
        metric_names
    )

    plot_df = df[
        [
            "cold_start_k",
            metric_col
        ]
    ].copy()

    plot_df[metric_col] = pd.to_numeric(
        plot_df[metric_col],
        errors="coerce"
    )

    plot_df = plot_df.dropna()

    plot_df["score_pct"] = (
        plot_df[metric_col] * 100
    )

    fig, ax = plt.subplots(
        figsize=(9, 6)
    )

    ax.plot(
        plot_df["cold_start_k"],
        plot_df["score_pct"],
        marker="o",
        linewidth=2
    )

    ax.set_xlabel(
        "Cold-Start K (Known Interactions)"
    )

    ax.set_ylabel(
        ylabel + " (%)"
    )

    ax.set_title(
        title
    )

    ax.set_xticks(
        [1, 3, 5]
    )

    ax.set_xlim(
        0.7,
        5.3
    )

    ax.grid(
        alpha=0.25
    )

    for _, row in plot_df.iterrows():

        ax.annotate(
            f"{row['score_pct']:.2f}%",
            (
                row["cold_start_k"],
                row["score_pct"]
            ),
            xytext=(0, 10),
            textcoords="offset points",
            ha="center",
            fontsize=9
        )

    fig.tight_layout()

    fig.savefig(
        FIGURES / filename,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)


# ------------------------------------------------------------
# 5. Combined cold-start chart
# ------------------------------------------------------------

def plot_cold_start_combined(df):

    ndcg_col = get_metric_col(
        df,
        [
            "ndcg_at_k",
            "ndcg"
        ]
    )

    recall_col = get_metric_col(
        df,
        [
            "recall_at_k",
            "recall"
        ]
    )

    p = df[
        [
            "cold_start_k",
            ndcg_col,
            recall_col
        ]
    ].copy()

    p[ndcg_col] = pd.to_numeric(
        p[ndcg_col],
        errors="coerce"
    )

    p[recall_col] = pd.to_numeric(
        p[recall_col],
        errors="coerce"
    )

    p = p.dropna()

    fig, ax = plt.subplots(
        figsize=(10, 6)
    )

    ax.plot(
        p["cold_start_k"],
        p[ndcg_col] * 100,
        marker="o",
        linewidth=2,
        label="NDCG@K"
    )

    ax.plot(
        p["cold_start_k"],
        p[recall_col] * 100,
        marker="s",
        linewidth=2,
        label="Recall@K"
    )

    ax.set_xlabel(
        "Cold-Start K (Known Interactions)"
    )

    ax.set_ylabel(
        "Score (%)"
    )

    ax.set_title(
        "Hybrid Cold-Start Performance"
    )

    ax.set_xticks(
        [1, 3, 5]
    )

    ax.set_xlim(
        0.7,
        5.3
    )

    ax.legend()

    ax.grid(
        alpha=0.25
    )

    fig.tight_layout()

    fig.savefig(
        FIGURES / "06c_cold_start_summary.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)


# ------------------------------------------------------------
# Main
# ------------------------------------------------------------

def main():

    print("=" * 70)
    print("16B - CORRECTED FINAL VISUALIZATIONS")
    print("=" * 70)

    require_file(FINAL_METRICS)
    require_file(COLD_START)
    require_file(QUALITY)

    print("\n1. Memperbaiki Coverage vs NDCG...")
    coverage = fix_coverage_vs_ndcg()
    print(
        f"   Models: {len(coverage)}"
    )

    print("\n2. Memperbaiki Novelty vs Hit Rate...")
    novelty = fix_novelty_vs_hit_rate()
    print(
        f"   Models: {len(novelty)}"
    )

    print("\n3. Membaca cold-start dengan mapping aman...")
    cold = prepare_cold_start_hybrid()

    print(
        "\nCold-start K yang berhasil dikenali:"
    )

    print(
        cold[
            "cold_start_k"
        ]
        .astype(int)
        .tolist()
    )

    expected = {1, 3, 5}
    actual = set(
        cold[
            "cold_start_k"
        ]
        .astype(int)
        .tolist()
    )

    if actual != expected:

        raise ValueError(
            "\nK cold-start tidak lengkap.\n"
            f"Diharapkan: {sorted(expected)}\n"
            f"Ditemukan : {sorted(actual)}\n\n"
            "Script dihentikan agar tidak menghasilkan grafik "
            "yang secara metodologis salah."
        )

    # --------------------------------------------------------
    # Save corrected cold-start table
    # --------------------------------------------------------

    cold.to_csv(
        TABLES / "table_cold_start_hybrid_fixed.csv",
        index=False,
        encoding="utf-8-sig"
    )

    # --------------------------------------------------------
    # Cold-start NDCG
    # --------------------------------------------------------

    plot_cold_start(
        cold,
        [
            "ndcg_at_k",
            "ndcg"
        ],
        "06b_cold_start_ndcg_fixed.png",
        "NDCG@K",
        "Cold-Start NDCG — Hybrid"
    )

    # --------------------------------------------------------
    # Cold-start Recall
    # --------------------------------------------------------

    plot_cold_start(
        cold,
        [
            "recall_at_k",
            "recall"
        ],
        "07b_cold_start_recall_fixed.png",
        "Recall@K",
        "Cold-Start Recall — Hybrid"
    )

    plot_cold_start_combined(
        cold
    )

    # --------------------------------------------------------
    # Summary
    # --------------------------------------------------------

    summary = [
        "16B - CORRECTED FINAL VISUALIZATIONS",
        "",
        "Tujuan:",
        "- Memperbaiki label overlap pada Coverage vs NDCG.",
        "- Memperbaiki label overlap pada Novelty vs Hit Rate.",
        "- Memetakan cold-start berdasarkan K=1, K=3, K=5.",
        "",
        "Cold-start yang digunakan:",
        "- K=1",
        "- K=3",
        "- K=5",
        "",
        "PENTING:",
        "Script tidak menghitung ulang rekomendasi.",
        "Script tidak training model.",
        "Script tidak membaca raw interactions.",
        "Script tidak mengubah hasil evaluasi.",
        "",
        "Output:",
        "- 03b_coverage_vs_ndcg_fixed.png",
        "- 04b_novelty_vs_hit_rate_fixed.png",
        "- 06b_cold_start_ndcg_fixed.png",
        "- 07b_cold_start_recall_fixed.png",
        "- 06c_cold_start_summary.png",
        "- table_cold_start_hybrid_fixed.csv",
    ]

    (
        OUT / "visualization_fix_summary.txt"
    ).write_text(
        "\n".join(summary),
        encoding="utf-8"
    )

    print("\n" + "=" * 70)
    print("16B SELESAI")
    print("=" * 70)

    print(
        f"Output folder: {OUT}"
    )

    print("\nFixed figures:")

    for name in [
        "03b_coverage_vs_ndcg_fixed.png",
        "04b_novelty_vs_hit_rate_fixed.png",
        "06b_cold_start_ndcg_fixed.png",
        "07b_cold_start_recall_fixed.png",
        "06c_cold_start_summary.png",
    ]:
        print(
            f"  - {name}"
        )

    print(
        "\nTidak ada model yang dihitung ulang."
    )


if __name__ == "__main__":
    main()
