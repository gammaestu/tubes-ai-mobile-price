"""
02_baseline_rf.py
Pemodelan Baseline Random Forest Murni (Menggunakan Seluruh 20 Fitur Penuh)
Proyek: Klasifikasi Kelas Harga Smartphone Menggunakan Hybrid GA-Random Forest
"""

from pathlib import Path
import sys
import time
from typing import Any

import matplotlib
matplotlib.use("Agg")  # Backend non-GUI agar penyimpanan gambar 300 DPI berjalan tanpa pop-up
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split


RANDOM_STATE = 42
TARGET_COL = "price_range"

KELAS_NAMES = [
    "0 - Low Cost",
    "1 - Medium Cost",
    "2 - High Cost",
    "3 - Very High Cost",
]


def get_project_paths() -> tuple[Path, Path, Path]:
    """Menentukan path absolut proyek agar aman dieksekusi dari direktori mana pun."""
    project_root = Path(__file__).resolve().parent.parent
    dataset_path = project_root / "dataset" / "train.csv"
    assets_dir = project_root / "web_frontend" / "assets"
    return project_root, dataset_path, assets_dir


def load_and_split_data(dataset_path: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """
    1 & 2. Memuat dataset/train.csv, memisahkan X (20 fitur) dan y (price_range),
           lalu melakukan Stratified Train-Test Split 80% (1.600) : 20% (400).
    """
    if not dataset_path.exists():
        print(f"[ERROR] Dataset tidak ditemukan di: {dataset_path}")
        print("Pastikan file 'train.csv' sudah diletakkan di dalam folder 'dataset/'.")
        sys.exit(1)

    df = pd.read_csv(dataset_path)
    if TARGET_COL not in df.columns:
        print(f"[ERROR] Kolom target '{TARGET_COL}' tidak ditemukan pada dataset!")
        sys.exit(1)

    X = df.drop(columns=[TARGET_COL])
    y = df[TARGET_COL]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        stratify=y,
        random_state=RANDOM_STATE,
    )
    return X_train, X_test, y_train, y_test


def save_confusion_matrix_chart(
    cm: np.ndarray,
    accuracy: float,
    macro_f1: float,
    output_path: Path,
) -> None:
    """
    5. Menyimpan grafik Confusion Matrix 4x4 beresolusi 300 DPI ke cm_baseline_rf.png.
    """
    sns.set_theme(style="white", context="notebook")
    plt.rcParams["font.sans-serif"] = ["Segoe UI", "DejaVu Sans", "Arial"]

    fig, ax = plt.subplots(figsize=(8.2, 6.8), facecolor="white")
    ax.set_facecolor("white")

    # Hitung persentase per baris (terhadap aktual tiap kelas) untuk anotasi informatif
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_pct = np.divide(cm, row_sums, out=np.zeros_like(cm, dtype=float), where=row_sums != 0) * 100.0

    annot_labels = np.empty(cm.shape, dtype=object)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            annot_labels[i, j] = f"{cm[i, j]}\n({cm_pct[i, j]:.1f}%)"

    x_tick_labels = [
        "0\nLow Cost",
        "1\nMedium Cost",
        "2\nHigh Cost",
        "3\nVery High Cost",
    ]

    sns.heatmap(
        cm,
        annot=annot_labels,
        fmt="",
        cmap="Blues",
        cbar=True,
        square=True,
        linewidths=1.2,
        linecolor="white",
        xticklabels=x_tick_labels,
        yticklabels=KELAS_NAMES,
        cbar_kws={"shrink": 0.82, "label": "Jumlah Sampel Uji"},
        annot_kws={"size": 10.5, "weight": "bold"},
        ax=ax,
    )

    ax.set_title(
        "Confusion Matrix - Baseline Random Forest (20 Fitur Penuh)",
        fontsize=13.5,
        fontweight="bold",
        color="#0F172A",
        pad=24,
    )
    ax.text(
        0.5,
        1.02,
        f"Data Uji: {int(cm.sum())} Sampel | Accuracy: {accuracy * 100:.2f}% | Macro F1-Score: {macro_f1 * 100:.2f}%",
        transform=ax.transAxes,
        ha="center",
        va="bottom",
        fontsize=10,
        color="#475569",
    )

    ax.set_xlabel("Kelas Prediksi Model (Predicted Label)", fontsize=11, fontweight="semibold", color="#1E293B", labelpad=10)
    ax.set_ylabel("Kelas Aktual Sebenarnya (True Label)", fontsize=11, fontweight="semibold", color="#1E293B", labelpad=10)
    ax.tick_params(axis="x", rotation=0, labelsize=9.5)
    ax.tick_params(axis="y", rotation=0, labelsize=9.5)

    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def evaluate_baseline_rf() -> dict[str, Any]:
    """Menjalankan seluruh pipeline pelatihan, evaluasi, pelaporan terminal, dan ekspor grafik."""
    project_root, dataset_path, assets_dir = get_project_paths()

    print("=" * 78)
    print("BASELINE MODEL - RANDOM FOREST MURNI (SELURUH 20 FITUR)")
    print("=" * 78)
    print(f"Lokasi Dataset : {dataset_path}")

    # 1 & 2. Load & Stratified Split 80:20
    X_train, X_test, y_train, y_test = load_and_split_data(dataset_path)
    print(f"Total Fitur (X): {X_train.shape[1]} fitur")
    print(f"Data Latih     : {X_train.shape[0]} sampel (80% - Stratified, random_state={RANDOM_STATE})")
    print(f"Data Uji       : {X_test.shape[0]} sampel  (20% - Stratified, random_state={RANDOM_STATE})")

    # Inisialisasi model sesuai spesifikasi
    rf_baseline = RandomForestClassifier(
        n_estimators=100,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )

    # 5-Fold Stratified Cross-Validation pada data latih (1.600 sampel)
    cv_splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    t_cv_start = time.perf_counter()
    cv_scores = cross_val_score(
        rf_baseline,
        X_train,
        y_train,
        cv=cv_splitter,
        scoring="accuracy",
        n_jobs=-1,
    )
    cv_elapsed = time.perf_counter() - t_cv_start
    cv_mean = float(np.mean(cv_scores))
    cv_std = float(np.std(cv_scores))

    # 3. Pelatihan model pada seluruh data latih (20 fitur) & pencatatan waktu komputasi
    t_fit_start = time.perf_counter()
    rf_baseline.fit(X_train, y_train)
    fit_elapsed = time.perf_counter() - t_fit_start

    # Prediksi dan evaluasi metrik pada data uji (400 sampel)
    y_pred = rf_baseline.predict(X_test)
    acc = float(accuracy_score(y_test, y_pred))
    macro_prec = float(precision_score(y_test, y_pred, average="macro", zero_division=0))
    macro_rec = float(recall_score(y_test, y_pred, average="macro", zero_division=0))
    macro_f1 = float(f1_score(y_test, y_pred, average="macro", zero_division=0))
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1, 2, 3])

    # 4a. Cetak Skor 5-Fold CV & Waktu Komputasi
    print("\n" + "-" * 78)
    print("1. VALIDASI SILANG (5-FOLD STRATIFIED CV PADA DATA LATIH)")
    print("-" * 78)
    folds_str = ", ".join([f"Fold-{i + 1}: {s * 100:.2f}%" for i, s in enumerate(cv_scores)])
    print(f"Skor Tiap Fold          : {folds_str}")
    print(f"Rata-rata 5-Fold CV     : {cv_mean:.4f} ({cv_mean * 100:.2f}% ± {cv_std * 100:.2f}%)")
    print(f"Waktu Komputasi 5-Fold  : {cv_elapsed:.4f} detik")

    # 4b. Cetak Metrik Utama Data Uji & Waktu Pelatihan
    print("\n" + "-" * 78)
    print("2. EVALUASI PERFORMA PADA DATA UJI (400 SAMPEL)")
    print("-" * 78)
    print(f"Accuracy                : {acc:.4f} ({acc * 100:.2f}%)")
    print(f"Macro Precision         : {macro_prec:.4f} ({macro_prec * 100:.2f}%)")
    print(f"Macro Recall            : {macro_rec:.4f} ({macro_rec * 100:.2f}%)")
    print(f"Macro F1-Score          : {macro_f1:.4f} ({macro_f1 * 100:.2f}%)")
    print(f"Waktu Pelatihan Model   : {fit_elapsed:.4f} detik")

    # 4c. Cetak Classification Report per Kelas (0, 1, 2, 3)
    print("\n" + "-" * 78)
    print("3. CLASSIFICATION REPORT PER KELAS (0, 1, 2, 3)")
    print("-" * 78)
    report_text = classification_report(
        y_test,
        y_pred,
        labels=[0, 1, 2, 3],
        target_names=KELAS_NAMES,
        digits=4,
        zero_division=0,
    )
    print(report_text.rstrip())

    # 4d. Cetak Top 10 Feature Importance
    print("\n" + "-" * 78)
    print("4. TOP 10 FEATURE IMPORTANCE (GINI IMPORTANCE)")
    print("-" * 78)
    fi_series = pd.Series(rf_baseline.feature_importances_, index=X_train.columns).sort_values(ascending=False)
    top10_fi = fi_series.head(10)

    fi_df = pd.DataFrame({
        "Peringkat": range(1, len(top10_fi) + 1),
        "Nama Fitur": top10_fi.index,
        "Importance": top10_fi.values.round(4),
        "Kontribusi (%)": (top10_fi.values * 100.0).round(2),
        "Kumulatif (%)": (top10_fi.values.cumsum() * 100.0).round(2),
    })
    print(fi_df.to_string(index=False))

    # 5. Simpan Confusion Matrix 4x4 (300 DPI)
    print("\n" + "-" * 78)
    print("5. PENYIMPANAN GRAFIK CONFUSION MATRIX (300 DPI)")
    print("-" * 78)
    assets_dir.mkdir(parents=True, exist_ok=True)
    cm_output_path = assets_dir / "cm_baseline_rf.png"
    save_confusion_matrix_chart(cm, acc, macro_f1, cm_output_path)
    print(f"[SUKSES] Tersimpan: {cm_output_path.relative_to(project_root)}")

    print("\n" + "=" * 78)
    print("EVALUASI BASELINE RANDOM FOREST SELESAI!")
    print("=" * 78)

    return {
        "n_features": int(X_train.shape[1]),
        "selected_features": X_train.columns.tolist(),
        "cv_mean": cv_mean,
        "cv_std": cv_std,
        "accuracy": acc,
        "macro_precision": macro_prec,
        "macro_recall": macro_rec,
        "macro_f1": macro_f1,
        "train_time_sec": fit_elapsed,
        "cv_time_sec": cv_elapsed,
        "confusion_matrix": cm.tolist(),
        "feature_importances": fi_series.to_dict(),
    }


if __name__ == "__main__":
    evaluate_baseline_rf()
