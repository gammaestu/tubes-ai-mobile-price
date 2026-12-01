"""
01_eksplorasi_data.py
Eksplorasi Data (EDA) & Audit Kualitas Dataset Mobile Price Classification
Arsitektur: Offline Compute -> Static Assets (Web Front-End)
"""

from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")  # Backend non-interaktif agar aman dijalankan tanpa jendela pop-up GUI
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


# Pemetaan label kelas target price_range
KELAS_HARGA = {
    0: "Low Cost (0)",
    1: "Medium Cost (1)",
    2: "High Cost (2)",
    3: "Very High Cost (3)",
}

TARGET_COL = "price_range"


def get_project_paths() -> tuple[Path, Path, Path]:
    """
    Menentukan path proyek secara absolut berbasis lokasi file skrip ini,
    sehingga aman dijalankan dari root 'tubes-ai-mobile-price/' maupun folder lain.
    """
    project_root = Path(__file__).resolve().parent.parent
    dataset_path = project_root / "dataset" / "train.csv"
    assets_dir = project_root / "web_frontend" / "assets"
    return project_root, dataset_path, assets_dir


def load_dataset(dataset_path: Path) -> pd.DataFrame:
    """Memuat dataset train.csv dan memvalidasi keberadaan serta kolom targetnya."""
    print("=" * 78)
    print("EKSPLORASI DATA (EDA) - KLASIFIKASI KELAS HARGA SMARTPHONE")
    print("=" * 78)
    print(f"Lokasi Dataset : {dataset_path}")

    if not dataset_path.exists():
        print("\n[ERROR] File 'dataset/train.csv' tidak ditemukan!")
        print("Pastikan file 'train.csv' dari Kaggle sudah disalin ke folder 'dataset/'.")
        sys.exit(1)

    df = pd.read_csv(dataset_path)
    if TARGET_COL not in df.columns:
        print(f"\n[ERROR] Kolom target '{TARGET_COL}' tidak ditemukan di dalam dataset!")
        sys.exit(1)

    baris, kolom = df.shape
    status_dimensi = "SESUAI (2000 x 21)" if (baris, kolom) == (2000, 21) else f"BERBEDA ({baris} x {kolom})"
    print(f"Dimensi Data   : {baris} baris x {kolom} kolom [{status_dimensi}]")
    print("\nLima Baris Pertama Dataset:")
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 1200)
    print(df.head(5))
    return df


def audit_data_quality(df: pd.DataFrame) -> None:
    """
    1. Audit kualitas data:
       - Jumlah missing value per kolom
       - Jumlah baris duplikat
       - Tipe data (dtype)
       - Statistik deskriptif (min, max, mean, std)
    """
    print("\n" + "=" * 78)
    print("1. AUDIT KUALITAS DATA & STATISTIK DESKRIPTIF")
    print("=" * 78)

    total_missing = int(df.isna().sum().sum())
    jumlah_duplikat = int(df.duplicated().sum())

    print(f"Total Missing Value Keseluruhan : {total_missing}")
    print(f"Jumlah Baris Data Duplikat      : {jumlah_duplikat}")

    audit_table = pd.DataFrame({
        "Tipe Data": df.dtypes.astype(str),
        "Missing": df.isna().sum(),
        "Min": df.min().round(3),
        "Max": df.max().round(3),
        "Mean": df.mean().round(3),
        "Std": df.std().round(3),
    })
    audit_table.index.name = "Nama Kolom"

    print("\nRingkasan per Kolom (Tipe Data, Missing Value, Min, Max, Mean, Std):")
    print(audit_table.to_string())


def analyze_class_distribution(df: pd.DataFrame) -> pd.DataFrame:
    """
    2. Cek distribusi jumlah & persentase tiap kelas target price_range.
    """
    print("\n" + "=" * 78)
    print("2. DISTRIBUSI KELAS TARGET (price_range)")
    print("=" * 78)

    counts = df[TARGET_COL].value_counts().reindex([0, 1, 2, 3], fill_value=0)
    percentages = (counts / len(df)) * 100.0

    dist_df = pd.DataFrame({
        "Kode Kelas": [0, 1, 2, 3],
        "Nama Kelas": [KELAS_HARGA[k] for k in [0, 1, 2, 3]],
        "Jumlah Sampel": counts.values,
        "Persentase (%)": percentages.round(2).values,
    })

    print(dist_df.to_string(index=False))

    is_balanced = counts.nunique() == 1
    status_balance = "SEIMBANG SEMPURNA (Balanced)" if is_balanced else "TIDAK SEIMBANG (Imbalanced)"
    print(f"\nStatus Distribusi Kelas : {status_balance}")
    return dist_df


def analyze_feature_correlations(df: pd.DataFrame) -> tuple[pd.Series, pd.DataFrame]:
    """
    3. Hitung korelasi Pearson seluruh 20 fitur terhadap price_range
       dan cetak urutannya dari tertinggi ke terendah di terminal.
    """
    print("\n" + "=" * 78)
    print("3. KORELASI PEARSON 20 FITUR TERHADAP TARGET (price_range)")
    print("   (Diurutkan dari Tertinggi ke Terendah)")
    print("=" * 78)

    corr_matrix = df.corr(method="pearson", numeric_only=True)
    target_corr = corr_matrix[TARGET_COL].drop(labels=[TARGET_COL]).sort_values(ascending=False)

    corr_report = pd.DataFrame({
        "Peringkat": range(1, len(target_corr) + 1),
        "Fitur": target_corr.index,
        "Korelasi Pearson (r)": target_corr.values.round(4),
        "|r| (Absolut)": target_corr.abs().values.round(4),
    })
    print(corr_report.to_string(index=False))

    top_feature = target_corr.index[0]
    top_val = target_corr.iloc[0]
    print(f"\nInsight Utama : Fitur '{top_feature}' memiliki korelasi paling dominan (r = {top_val:.4f}).")
    return target_corr, corr_matrix


def save_class_distribution_chart(dist_df: pd.DataFrame, output_path: Path) -> None:
    """
    4a. Simpan diagram batang distribusi 4 kelas harga (300 DPI) ke eda_distribusi_kelas.png.
    """
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams["font.sans-serif"] = ["Segoe UI", "DejaVu Sans", "Arial"]
    plt.rcParams["axes.edgecolor"] = "#CBD5E1"
    plt.rcParams["axes.linewidth"] = 0.9

    fig, ax = plt.subplots(figsize=(8.5, 5.4), facecolor="white")
    ax.set_facecolor("white")

    colors = ["#0EA5E9", "#3B82F6", "#6366F1", "#8B5CF6"]
    x_pos = np.arange(len(dist_df))
    counts = dist_df["Jumlah Sampel"].to_numpy()
    pcts = dist_df["Persentase (%)"].to_numpy()
    labels = [
        "0 - Low Cost",
        "1 - Medium Cost",
        "2 - High Cost",
        "3 - Very High Cost",
    ]

    bars = ax.bar(
        x_pos,
        counts,
        width=0.56,
        color=colors,
        edgecolor="#1E293B",
        linewidth=0.7,
        zorder=3,
    )

    max_count = max(counts.max(), 1)
    ax.set_ylim(0, max_count * 1.20)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(labels, fontsize=10.5, fontweight="semibold", color="#1E293B")
    ax.set_ylabel("Jumlah Smartphone (Sampel)", fontsize=11, fontweight="semibold", color="#1E293B")
    ax.set_xlabel("Kelas Harga Target (price_range)", fontsize=11, fontweight="semibold", color="#1E293B", labelpad=8)

    ax.set_title(
        "Distribusi Kelas Target Harga Smartphone",
        fontsize=14,
        fontweight="bold",
        color="#0F172A",
        pad=18,
    )
    ax.text(
        0.5,
        1.02,
        f"Total Dataset: {int(counts.sum()):,} Sampel | Proporsi Seimbang Antar Kelas",
        transform=ax.transAxes,
        ha="center",
        va="bottom",
        fontsize=10,
        color="#475569",
    )

    # Anotasi jumlah & persentase di atas tiap batang
    for bar, count, pct in zip(bars, counts, pcts):
        ax.annotate(
            f"{int(count)} sampel\n({pct:.1f}%)",
            xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
            xytext=(0, 7),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=9.8,
            fontweight="bold",
            color="#1E293B",
        )

    ax.yaxis.grid(True, linestyle="--", alpha=0.55, color="#CBD5E1", zorder=0)
    ax.xaxis.grid(False)
    sns.despine(ax=ax, top=True, right=True)

    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def save_feature_correlation_chart(
    target_corr: pd.Series,
    corr_matrix: pd.DataFrame,
    output_path: Path,
) -> None:
    """
    4b. Simpan diagram batang horizontal korelasi 20 fitur terhadap price_range
        beserta heatmap korelasi fitur utama (300 DPI) ke eda_korelasi_fitur.png.
    """
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams["font.sans-serif"] = ["Segoe UI", "DejaVu Sans", "Arial"]

    fig, (ax_bar, ax_heat) = plt.subplots(
        1,
        2,
        figsize=(16.5, 7.8),
        facecolor="white",
        gridspec_kw={"width_ratios": [1.05, 1.15]},
    )

    # --- PANEL KIRI: Diagram Batang Horizontal Korelasi 20 Fitur terhadap price_range ---
    ax_bar.set_facecolor("white")
    sorted_corr = target_corr.sort_values(ascending=True)  # Ascending agar tertinggi berada di paling atas barh
    y_pos = np.arange(len(sorted_corr))
    values = sorted_corr.to_numpy()

    bar_colors = []
    for val in values:
        if val >= 0.50:
            bar_colors.append("#2563EB")  # Korelasi positif kuat
        elif val >= 0.10:
            bar_colors.append("#0EA5E9")  # Korelasi positif moderat
        elif val >= 0.0:
            bar_colors.append("#64748B")  # Korelasi positif sangat lemah
        else:
            bar_colors.append("#EF4444")  # Korelasi negatif

    ax_bar.barh(
        y_pos,
        values,
        height=0.68,
        color=bar_colors,
        edgecolor="#1E293B",
        linewidth=0.5,
        zorder=3,
    )
    ax_bar.axvline(0, color="#334155", linewidth=1.0, linestyle="-", zorder=4)

    min_val = min(values.min(), -0.05)
    max_val = max(values.max(), 0.25)
    ax_bar.set_xlim(min_val - 0.14, max_val + 0.16)
    ax_bar.set_yticks(y_pos)
    ax_bar.set_yticklabels(sorted_corr.index, fontsize=9.8, fontweight="medium", color="#1E293B")
    ax_bar.set_xlabel("Koefisien Korelasi Pearson (r)", fontsize=10.5, fontweight="semibold", color="#1E293B")
    ax_bar.set_title(
        "Peringkat Korelasi 20 Fitur terhadap price_range",
        fontsize=12.8,
        fontweight="bold",
        color="#0F172A",
        pad=12,
    )

    for idx, val in enumerate(values):
        offset = 0.015 if val >= 0 else -0.015
        align = "left" if val >= 0 else "right"
        ax_bar.text(
            val + offset,
            idx,
            f"{val:+.4f}",
            va="center",
            ha=align,
            fontsize=8.8,
            fontweight="semibold",
            color="#0F172A",
        )

    ax_bar.xaxis.grid(True, linestyle="--", alpha=0.55, color="#CBD5E1", zorder=0)
    ax_bar.yaxis.grid(False)
    sns.despine(ax=ax_bar, top=True, right=True)

    # --- PANEL KANAN: Heatmap Korelasi Utama (Top 10 Fitur |r| Tertinggi + price_range) ---
    ax_heat.set_facecolor("white")
    top_features = target_corr.abs().sort_values(ascending=False).head(10).index.tolist()
    heatmap_cols = [TARGET_COL] + top_features
    sub_corr = corr_matrix.loc[heatmap_cols, heatmap_cols]

    sns.heatmap(
        sub_corr,
        ax=ax_heat,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        vmin=-1.0,
        vmax=1.0,
        center=0.0,
        square=True,
        linewidths=0.6,
        linecolor="white",
        cbar_kws={"shrink": 0.82, "label": "Korelasi Pearson (r)"},
        annot_kws={"size": 8.5, "weight": "medium"},
    )
    ax_heat.set_title(
        "Heatmap Matriks Korelasi Utama (Top 10 Fitur & Target)",
        fontsize=12.8,
        fontweight="bold",
        color="#0F172A",
        pad=12,
    )
    ax_heat.tick_params(axis="x", rotation=40, labelsize=9.2)
    ax_heat.tick_params(axis="y", rotation=0, labelsize=9.2)
    for tick_label in ax_heat.get_xticklabels():
        tick_label.set_horizontalalignment("right")

    fig.suptitle(
        "Analisis Korelasi Fitur Spesifikasi Smartphone terhadap Kelas Harga",
        fontsize=15,
        fontweight="bold",
        color="#0F172A",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95], w_pad=3.0)
    fig.savefig(output_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> None:
    project_root, dataset_path, assets_dir = get_project_paths()
    df = load_dataset(dataset_path)

    # 1. Audit kualitas data & statistik deskriptif
    audit_data_quality(df)

    # 2. Distribusi jumlah & persentase kelas target
    dist_df = analyze_class_distribution(df)

    # 3. Korelasi Pearson seluruh 20 fitur terhadap price_range
    target_corr, corr_matrix = analyze_feature_correlations(df)

    # 4. Simpan visualisasi beresolusi tinggi (300 DPI)
    print("\n" + "=" * 78)
    print("4. PENYIMPANAN VISUALISASI EDA (300 DPI)")
    print("=" * 78)

    assets_dir.mkdir(parents=True, exist_ok=True)
    dist_chart_path = assets_dir / "eda_distribusi_kelas.png"
    corr_chart_path = assets_dir / "eda_korelasi_fitur.png"

    save_class_distribution_chart(dist_df, dist_chart_path)
    print(f"[SUKSES] Tersimpan: {dist_chart_path.relative_to(project_root)}")

    save_feature_correlation_chart(target_corr, corr_matrix, corr_chart_path)
    print(f"[SUKSES] Tersimpan: {corr_chart_path.relative_to(project_root)}")

    print("\n" + "=" * 78)
    print("EKSPLORASI DATA SELESAI DENGAN SUKSES!")
    print("=" * 78)


if __name__ == "__main__":
    main()
