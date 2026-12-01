"""
03_hybrid_ga_rf.py
Implementasi Inti: Sequential Hybrid Genetic Algorithm - Random Forest (GA-RF)
untuk Seleksi Fitur, Klasifikasi Kelas Harga Smartphone, dan Ekspor Jembatan JSON Statis.

Arsitektur Offline Compute -> Static JSON Bridge:
1. Pembagian data identik dengan Baseline (Stratified 80:20, random_state=42)
2. Evaluasi pembanding langsung Baseline Random Forest (20 fitur penuh)
3. Evolusi Genetic Algorithm eksplisit (Populasi=20, Generasi=15, Crossover=0.8, Mutasi=0.1, Turnamen=3, Elitisme=2)
4. Pelatihan & evaluasi model final Hybrid GA-RF pada subset fitur terpilih
5. Ekspor 3 visualisasi 300 DPI ke web_frontend/assets/
6. Ekspor kontrak data_hasil.json lengkap (termasuk 40 sampel uji & 25 decision tree untuk inferensi JS di browser)
"""

import json
from pathlib import Path
import sys
import time
from typing import Any

import matplotlib
matplotlib.use("Agg")  # Backend non-GUI agar penyimpanan PNG 300 DPI berjalan mulus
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
    precision_recall_fscore_support,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split


# ==============================================================================
# KONFIGURASI EKSPERIMEN & PARAMETER GENETIC ALGORITHM
# ==============================================================================
PROJECT_TITLE = (
    "Klasifikasi Kelas Harga Smartphone Berdasarkan Spesifikasi "
    "Menggunakan Hybrid GA-Random Forest"
)
DATASET_NAME = "Kaggle Mobile Price Classification (train.csv)"
RANDOM_STATE = 42
TARGET_COL = "price_range"
NUM_EXPORTED_TREES = 25

GA_CONFIG = {
    "population_size": 20,
    "generations": 15,
    "crossover_rate": 0.8,
    "mutation_rate": 0.1,
    "tournament_size": 3,
    "elitism": 2,
    "min_features": 3,
    "penalty_weight": 0.001,
    "random_state": RANDOM_STATE,
}

LABEL_KELAS_MAP = {
    "0": "Low Cost",
    "1": "Medium Cost",
    "2": "High Cost",
    "3": "Very High Cost",
}

KELAS_NAMES = [
    "0 - Low Cost",
    "1 - Medium Cost",
    "2 - High Cost",
    "3 - Very High Cost",
]


def get_project_paths() -> tuple[Path, Path, Path, Path]:
    """Menentukan path absolut proyek agar aman dieksekusi dari direktori mana pun."""
    project_root = Path(__file__).resolve().parent.parent
    dataset_path = project_root / "dataset" / "train.csv"
    assets_dir = project_root / "web_frontend" / "assets"
    json_output_path = project_root / "web_frontend" / "data_hasil.json"
    return project_root, dataset_path, assets_dir, json_output_path


def load_and_split_data(
    dataset_path: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """
    1. Memuat dataset/train.csv dan melakukan pembagian data yang IDENTIK dengan Baseline:
       Stratified Train-Test Split 80% (1.600 latih) : 20% (400 uji), random_state=42.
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
    return df, X_train, X_test, y_train, y_test


def compute_per_class_metrics(y_true: pd.Series, y_pred: np.ndarray) -> list[dict[str, Any]]:
    """Menghitung precision, recall, f1, dan support per kelas (0, 1, 2, 3) dibulatkan 4 desimal."""
    prec_arr, rec_arr, f1_arr, sup_arr = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=[0, 1, 2, 3],
        zero_division=0,
    )
    per_class: list[dict[str, Any]] = []
    for cls_id in range(4):
        per_class.append({
            "kelas": int(cls_id),
            "label": LABEL_KELAS_MAP[str(cls_id)],
            "precision": round(float(prec_arr[cls_id]), 4),
            "recall": round(float(rec_arr[cls_id]), 4),
            "f1": round(float(f1_arr[cls_id]), 4),
            "support": int(sup_arr[cls_id]),
        })
    return per_class


def train_and_evaluate_rf(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    cv_splitter: StratifiedKFold,
) -> dict[str, Any]:
    """
    Melatih RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    pada fitur yang diberikan serta menghitung seluruh metrik CV dan Data Uji.
    """
    rf = RandomForestClassifier(
        n_estimators=100,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )

    cv_scores = cross_val_score(
        rf,
        X_train,
        y_train,
        cv=cv_splitter,
        scoring="accuracy",
    )
    cv_mean = float(np.mean(cv_scores))
    cv_std = float(np.std(cv_scores))

    t_start = time.perf_counter()
    rf.fit(X_train, y_train)
    fit_time = time.perf_counter() - t_start

    y_pred = rf.predict(X_test)
    y_proba = rf.predict_proba(X_test)

    acc = float(accuracy_score(y_test, y_pred))
    macro_prec = float(precision_score(y_test, y_pred, average="macro", zero_division=0))
    macro_rec = float(recall_score(y_test, y_pred, average="macro", zero_division=0))
    macro_f1 = float(f1_score(y_test, y_pred, average="macro", zero_division=0))
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1, 2, 3])
    per_class = compute_per_class_metrics(y_test, y_pred)

    fi_series = pd.Series(rf.feature_importances_, index=X_train.columns).sort_values(ascending=False)
    cls_report = classification_report(
        y_test,
        y_pred,
        labels=[0, 1, 2, 3],
        target_names=KELAS_NAMES,
        digits=4,
        zero_division=0,
    )

    return {
        "model": rf,
        "n_features": int(X_train.shape[1]),
        "features": X_train.columns.tolist(),
        "cv_scores": [float(s) for s in cv_scores],
        "cv_mean": cv_mean,
        "cv_std": cv_std,
        "accuracy": acc,
        "macro_precision": macro_prec,
        "macro_recall": macro_rec,
        "macro_f1": macro_f1,
        "fit_time_sec": fit_time,
        "confusion_matrix": cm,
        "per_class_metrics": per_class,
        "feature_importances": fi_series,
        "classification_report": cls_report,
        "y_pred": y_pred,
        "y_proba": y_proba,
    }


# ==============================================================================
# MODUL OPERATOR GENETIC ALGORITHM (EKSPLISIT & TRANSPARAN)
# ==============================================================================
def enforce_min_features(chromosome: np.ndarray, min_features: int, rng: np.random.Generator) -> np.ndarray:
    """Memastikan kromosom memiliki minimal `min_features` (3) gen bernilai 1."""
    chrom = chromosome.copy()
    active_count = int(np.sum(chrom))
    if active_count < min_features:
        zero_indices = np.where(chrom == 0)[0]
        needed = min_features - active_count
        chosen = rng.choice(zero_indices, size=needed, replace=False)
        chrom[chosen] = 1
    return chrom


def initialize_population(
    pop_size: int,
    n_features: int,
    min_features: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Membangkitkan populasi awal berupa matriks biner berukuran (pop_size x n_features)."""
    population = np.zeros((pop_size, n_features), dtype=int)
    for i in range(pop_size):
        raw_chrom = rng.integers(0, 2, size=n_features, dtype=int)
        population[i] = enforce_min_features(raw_chrom, min_features, rng)
    return population


def evaluate_chromosome_fitness(
    chromosome: np.ndarray,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    cv_splitter: StratifiedKFold,
    penalty_weight: float,
    cache: dict[tuple[int, ...], tuple[float, float]],
) -> tuple[float, float]:
    """
    Menghitung nilai fitness satu kromosom:
        Fitness = Rata-rata Akurasi 5-Fold Stratified CV - (penalty_weight * (k / 20))
    Menggunakan memoization cache agar kromosom identik tidak perlu dihitung ulang.
    """
    chrom_key = tuple(int(bit) for bit in chromosome)
    if chrom_key in cache:
        return cache[chrom_key]

    n_total = len(chromosome)
    active_indices = np.where(chromosome == 1)[0]
    n_active = len(active_indices)

    X_subset = X_train.iloc[:, active_indices]
    rf = RandomForestClassifier(
        n_estimators=100,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    cv_scores = cross_val_score(
        rf,
        X_subset,
        y_train,
        cv=cv_splitter,
        scoring="accuracy",
    )
    cv_acc = float(np.mean(cv_scores))
    efficiency_penalty = penalty_weight * (n_active / n_total)
    fitness = cv_acc - efficiency_penalty

    cache[chrom_key] = (fitness, cv_acc)
    return fitness, cv_acc


def tournament_selection(
    population: np.ndarray,
    fitness_scores: np.ndarray,
    tournament_size: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Memilih 1 kromosom induk terbaik dari `tournament_size` kandidat acak."""
    candidate_idx = rng.choice(len(population), size=tournament_size, replace=False)
    best_local_idx = candidate_idx[int(np.argmax(fitness_scores[candidate_idx]))]
    return population[best_local_idx].copy()


def two_point_crossover(
    parent1: np.ndarray,
    parent2: np.ndarray,
    crossover_rate: float,
    min_features: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Melakukan rekombinasi Two-Point Crossover antar dua kromosom induk."""
    n_genes = len(parent1)
    if rng.random() < crossover_rate:
        pt1, pt2 = sorted(rng.choice(range(1, n_genes), size=2, replace=False))
        child1 = np.concatenate([parent1[:pt1], parent2[pt1:pt2], parent1[pt2:]])
        child2 = np.concatenate([parent2[:pt1], parent1[pt1:pt2], parent2[pt2:]])
    else:
        child1 = parent1.copy()
        child2 = parent2.copy()

    child1 = enforce_min_features(child1, min_features, rng)
    child2 = enforce_min_features(child2, min_features, rng)
    return child1, child2


def bit_flip_mutation(
    chromosome: np.ndarray,
    mutation_rate: float,
    min_features: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Membalikkan bit (0 <-> 1) pada tiap gen berdasarkan probabilitas `mutation_rate`."""
    mutated = chromosome.copy()
    flip_mask = rng.random(len(mutated)) < mutation_rate
    mutated[flip_mask] = 1 - mutated[flip_mask]
    return enforce_min_features(mutated, min_features, rng)


def run_genetic_algorithm(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    cv_splitter: StratifiedKFold,
    config: dict[str, Any],
) -> dict[str, Any]:
    """
    Menjalankan evolusi Genetic Algorithm selama 15 generasi untuk mencari
    subset fitur paling optimal pada Random Forest.
    """
    rng = np.random.default_rng(config["random_state"])
    n_features = X_train.shape[1]
    pop_size = config["population_size"]
    generations = config["generations"]
    crossover_rate = config["crossover_rate"]
    mutation_rate = config["mutation_rate"]
    tournament_size = config["tournament_size"]
    elitism = config["elitism"]
    min_features = config["min_features"]
    penalty_weight = config["penalty_weight"]

    print("\n" + "=" * 82)
    print("EVOLUSI GENETIC ALGORITHM UNTUK SELEKSI FITUR (HYBRID GA-RF)")
    print("=" * 82)
    print(
        f"Parameter GA : Populasi={pop_size} | Generasi={generations} | "
        f"Crossover={crossover_rate} | Mutasi={mutation_rate} | "
        f"Turnamen={tournament_size} | Elitisme={elitism}"
    )
    print("-" * 82)

    t_ga_start = time.perf_counter()
    population = initialize_population(pop_size, n_features, min_features, rng)
    fitness_cache: dict[tuple[int, ...], tuple[float, float]] = {}

    history: list[dict[str, Any]] = []
    global_best_fitness = -np.inf
    global_best_cv_acc = 0.0
    global_best_chromosome = population[0].copy()

    for gen in range(1, generations + 1):
        fitness_scores = np.zeros(pop_size, dtype=float)
        cv_accuracies = np.zeros(pop_size, dtype=float)

        for idx in range(pop_size):
            fit_val, cv_val = evaluate_chromosome_fitness(
                population[idx],
                X_train,
                y_train,
                cv_splitter,
                penalty_weight,
                fitness_cache,
            )
            fitness_scores[idx] = fit_val
            cv_accuracies[idx] = cv_val

        sorted_indices = np.argsort(fitness_scores)[::-1]
        best_idx = int(sorted_indices[0])

        gen_best_fitness = float(fitness_scores[best_idx])
        gen_avg_fitness = float(np.mean(fitness_scores))
        gen_best_cv = float(cv_accuracies[best_idx])
        gen_best_chrom = population[best_idx].copy()
        gen_best_num_feat = int(np.sum(gen_best_chrom))

        if gen_best_fitness > global_best_fitness:
            global_best_fitness = gen_best_fitness
            global_best_cv_acc = gen_best_cv
            global_best_chromosome = gen_best_chrom.copy()

        history.append({
            "generasi": int(gen),
            "best_fitness": round(gen_best_fitness, 4),
            "avg_fitness": round(gen_avg_fitness, 4),
            "best_num_features": int(gen_best_num_feat),
        })

        print(
            f"[Generasi {gen:02d}/{generations:02d}] "
            f"Best Fitness: {gen_best_fitness:.5f} | "
            f"Avg Fitness: {gen_avg_fitness:.5f} | "
            f"Best CV Acc: {gen_best_cv * 100:.2f}% | "
            f"Fitur Aktif: {gen_best_num_feat:2d}/{n_features}"
        )

        if gen < generations:
            next_population: list[np.ndarray] = []

            # 1. Elitisme: pertahankan 2 kromosom terbaik secara utuh
            for elite_rank in range(elitism):
                elite_chrom = population[int(sorted_indices[elite_rank])].copy()
                next_population.append(elite_chrom)

            # 2. Seleksi Turnamen + Crossover + Mutasi
            while len(next_population) < pop_size:
                parent1 = tournament_selection(population, fitness_scores, tournament_size, rng)
                parent2 = tournament_selection(population, fitness_scores, tournament_size, rng)

                child1, child2 = two_point_crossover(
                    parent1, parent2, crossover_rate, min_features, rng
                )
                child1 = bit_flip_mutation(child1, mutation_rate, min_features, rng)
                child2 = bit_flip_mutation(child2, mutation_rate, min_features, rng)

                next_population.append(child1)
                if len(next_population) < pop_size:
                    next_population.append(child2)

            population = np.array(next_population, dtype=int)

    ga_elapsed = time.perf_counter() - t_ga_start
    feature_names = X_train.columns.tolist()
    # Urutan fitur terpilih mengikuti urutan kolom asli X
    selected_features = [col for col, bit in zip(feature_names, global_best_chromosome) if bit == 1]
    eliminated_features = [col for col, bit in zip(feature_names, global_best_chromosome) if bit == 0]

    print("-" * 82)
    print(f"Optimasi GA Selesai dalam {ga_elapsed:.2f} detik ({len(fitness_cache)} kombinasi unik dievaluasi).")
    print(f"Kromosom Terbaik : {global_best_chromosome.tolist()}")
    print(f"Best Fitness     : {global_best_fitness:.5f} (5-Fold CV Accuracy: {global_best_cv_acc * 100:.2f}%)")
    print(f"Subset Optimal   : {len(selected_features)} dari {n_features} fitur terpilih")

    return {
        "best_chromosome": global_best_chromosome,
        "best_fitness": global_best_fitness,
        "best_cv_accuracy": global_best_cv_acc,
        "selected_features": selected_features,
        "eliminated_features": eliminated_features,
        "history": history,
        "ga_time_sec": ga_elapsed,
        "unique_evaluations": len(fitness_cache),
    }


# ==============================================================================
# MODUL SELEKSI 40 SAMPEL UJI & EKSPOR 25 POHON KEPUTUSAN (JSON BRIDGE)
# ==============================================================================
def extract_clean_spec_dict(X_df: pd.DataFrame, row_pos: int) -> dict[str, int | float]:
    """Mengekstrak satu baris spesifikasi smartphone dengan tipe int/float asli yang bersih."""
    spec: dict[str, int | float] = {}
    for col in X_df.columns:
        val = X_df.iloc[row_pos][col]
        if pd.api.types.is_integer_dtype(X_df[col].dtype):
            spec[col] = int(val)
        else:
            spec[col] = round(float(val), 4)
    return spec


def select_40_representative_samples(
    X_test: pd.DataFrame,
    y_test: pd.Series,
    pred_baseline: np.ndarray,
    pred_hybrid: np.ndarray,
    proba_hybrid: np.ndarray,
) -> list[dict[str, Any]]:
    """
    Memilih 40 data uji nyata (10 sampel representatif per kelas 0-3),
    mencakup sampel tipikal berkeyakinan tinggi, sampel keunggulan Hybrid atas Baseline,
    serta beberapa sampel batas (borderline) antar kelas harga untuk kebutuhan demo.
    """
    y_true_arr = y_test.to_numpy()
    samples_out: list[dict[str, Any]] = []
    sample_id = 1

    for cls_id in range(4):
        cls_positions = np.where(y_true_arr == cls_id)[0]
        target_count = min(10, len(cls_positions))

        # Hitung margin probabilitas (selisih top-1 dan top-2) untuk mendeteksi sampel batas
        margins: dict[int, float] = {}
        for pos in cls_positions:
            sorted_p = np.sort(proba_hybrid[pos])[::-1]
            margins[int(pos)] = float(sorted_p[0] - sorted_p[1])

        chosen: list[int] = []

        # 1. Sampel di mana Hybrid GA-RF benar namun Baseline RF meleset (maks 2)
        hybrid_wins = [
            int(p) for p in cls_positions
            if pred_hybrid[p] == cls_id and pred_baseline[p] != cls_id
        ]
        hybrid_wins.sort(key=lambda p: margins[p], reverse=True)
        for p in hybrid_wins[:2]:
            if p not in chosen and len(chosen) < target_count:
                chosen.append(p)

        # 2. Sampel batas (borderline) yang berhasil diprediksi benar dengan margin tipis (maks 2)
        borderline_correct = [
            int(p) for p in cls_positions
            if pred_hybrid[p] == cls_id and int(p) not in chosen
        ]
        borderline_correct.sort(key=lambda p: margins[p])
        for p in borderline_correct[:2]:
            if len(chosen) < target_count:
                chosen.append(p)

        # 3. Sampel batas menantang / near-miss jika ada (maks 1 per kelas untuk kejujuran evaluasi)
        borderline_hard = [
            int(p) for p in cls_positions
            if pred_hybrid[p] != cls_id and int(p) not in chosen
        ]
        borderline_hard.sort(key=lambda p: margins[p])
        for p in borderline_hard[:1]:
            if len(chosen) < target_count:
                chosen.append(p)

        # 4. Sampel representatif tipikal sisanya (tersebar dari keyakinan tinggi ke moderat)
        remaining_correct = [
            int(p) for p in cls_positions
            if pred_hybrid[p] == cls_id and int(p) not in chosen
        ]
        remaining_correct.sort(key=lambda p: float(proba_hybrid[p, cls_id]), reverse=True)
        slots_left = target_count - len(chosen)
        if slots_left > 0 and remaining_correct:
            if len(remaining_correct) <= slots_left:
                chosen.extend(remaining_correct)
            else:
                pick_indices = np.linspace(0, len(remaining_correct) - 1, num=slots_left, dtype=int)
                for idx_pick in pick_indices:
                    cand = remaining_correct[int(idx_pick)]
                    if cand not in chosen:
                        chosen.append(cand)

        # Fallback pengaman bila masih kurang dari target_count
        for p in cls_positions:
            p_int = int(p)
            if len(chosen) >= target_count:
                break
            if p_int not in chosen:
                chosen.append(p_int)

        # Bangun objek sampel sesuai skema kontrak JSON
        for pos in chosen[:target_count]:
            actual_cls = int(y_true_arr[pos])
            base_cls = int(pred_baseline[pos])
            hyb_cls = int(pred_hybrid[pos])
            probs = [round(float(prob), 4) for prob in proba_hybrid[pos]]

            samples_out.append({
                "id": sample_id,
                "spesifikasi": extract_clean_spec_dict(X_test, pos),
                "kelas_aktual": actual_cls,
                "prediksi_baseline": base_cls,
                "prediksi_hybrid": hyb_cls,
                "probabilitas_hybrid": probs,
                "status_hybrid": "Benar" if hyb_cls == actual_cls else "Salah",
            })
            sample_id += 1

    return samples_out


def export_model_trees(
    rf_hybrid: RandomForestClassifier,
    df_full: pd.DataFrame,
    selected_features: list[str],
    num_trees: int = NUM_EXPORTED_TREES,
) -> dict[str, Any]:
    """
    Mengekspor rentang fitur terpilih serta struktur 25 pohon keputusan pertama
    milik model final Hybrid GA-RF dalam format kompak untuk inferensi nyata di JavaScript.
    """
    feature_ranges: dict[str, dict[str, int | float]] = {}
    for col in selected_features:
        series = df_full[col]
        is_int_col = pd.api.types.is_integer_dtype(series.dtype)

        min_val = int(series.min()) if is_int_col else round(float(series.min()), 4)
        max_val = int(series.max()) if is_int_col else round(float(series.max()), 4)
        med_raw = float(series.median())
        if is_int_col and med_raw.is_integer():
            med_val: int | float = int(med_raw)
        else:
            med_val = round(med_raw, 4)

        feature_ranges[col] = {
            "min": min_val,
            "max": max_val,
            "median": med_val,
        }

    trees_exported: list[dict[str, Any]] = []
    for estimator in rf_hybrid.estimators_[:num_trees]:
        tree_ = estimator.tree_
        node_count = int(tree_.node_count)

        feat_list: list[int] = []
        thresh_list: list[float] = []
        left_list: list[int] = []
        right_list: list[int] = []
        value_list: list[list[float]] = []

        for node_id in range(node_count):
            left_child = int(tree_.children_left[node_id])
            right_child = int(tree_.children_right[node_id])
            is_leaf = left_child == right_child  # Pada scikit-learn, keduanya bernilai -1 untuk leaf

            if is_leaf:
                feat_list.append(-1)
                thresh_list.append(0.0)
                left_list.append(-1)
                right_list.append(-1)
            else:
                feat_list.append(int(tree_.feature[node_id]))
                thresh_list.append(round(float(tree_.threshold[node_id]), 4))
                left_list.append(left_child)
                right_list.append(right_child)

            # Normalisasi distribusi kelas di node menjadi probabilitas 4 kelas (4 desimal)
            raw_vals = tree_.value[node_id][0]
            total_weight = float(np.sum(raw_vals))
            if total_weight > 0.0:
                probs = [round(float(v / total_weight), 4) for v in raw_vals]
            else:
                probs = [0.25, 0.25, 0.25, 0.25]
            value_list.append(probs)

        trees_exported.append({
            "feature": feat_list,
            "threshold": thresh_list,
            "left": left_list,
            "right": right_list,
            "value": value_list,
        })

    return {
        "features": list(selected_features),
        "feature_ranges": feature_ranges,
        "trees": trees_exported,
    }


def serialize_compact_json(obj: Any, indent: int = 2, level: int = 0) -> str:
    """
    Menghasilkan JSON yang rapi dan mudah dibaca manusia pada struktur objek utama,
    namun menempatkan array numerik/primitif dalam satu baris kompak sehingga ukuran file
    tetap sangat ringan (< 500 KB) dan 100% valid standar RFC 8259 JSON.
    """
    space = " " * (indent * level)
    child_space = " " * (indent * (level + 1))

    if isinstance(obj, dict):
        if not obj:
            return "{}"
        all_primitives = all(
            isinstance(v, (int, float, str, bool)) or v is None for v in obj.values()
        )
        if all_primitives and len(obj) <= 6:
            inline = json.dumps(obj, ensure_ascii=False)
            if len(inline) <= 110:
                return inline

        items = [
            f"{child_space}{json.dumps(str(k), ensure_ascii=False)}: {serialize_compact_json(v, indent, level + 1)}"
            for k, v in obj.items()
        ]
        return "{\n" + ",\n".join(items) + f"\n{space}}}"

    if isinstance(obj, list):
        if not obj:
            return "[]"
        # Array primitif (angka/string) -> 1 baris kompak
        if all(isinstance(el, (int, float, str, bool)) or el is None for el in obj):
            return json.dumps(obj, ensure_ascii=False)
        # Array distribusi value pohon (panjang > 4 berisi vektor 4 kelas) -> 1 baris kompak per pohon
        if len(obj) > 4 and all(
            isinstance(el, list) and all(isinstance(x, (int, float)) for x in el)
            for el in obj
        ):
            return json.dumps(obj, ensure_ascii=False)

        items = [f"{child_space}{serialize_compact_json(el, indent, level + 1)}" for el in obj]
        return "[\n" + ",\n".join(items) + f"\n{space}]"

    return json.dumps(obj, ensure_ascii=False)


def build_and_save_json_bridge(
    df_full: pd.DataFrame,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    baseline_res: dict[str, Any],
    hybrid_res: dict[str, Any],
    ga_res: dict[str, Any],
    json_output_path: Path,
) -> float:
    """
    Menyusun payload JSON sesuai kontrak skema ketat dan menyimpannya ke web_frontend/data_hasil.json.
    Mengembalikan ukuran file dalam satuan Kilobyte (KB).
    """
    n_initial = int(X_train.shape[1])
    n_selected = int(hybrid_res["n_features"])
    reduksi_persen = round(((n_initial - n_selected) / n_initial) * 100.0, 4)

    fi_hybrid_list = [
        {"fitur": str(feat), "importance": round(float(imp), 4)}
        for feat, imp in hybrid_res["feature_importances"].items()
    ]

    sampel_uji_40 = select_40_representative_samples(
        X_test=X_test,
        y_test=y_test,
        pred_baseline=baseline_res["y_pred"],
        pred_hybrid=hybrid_res["y_pred"],
        proba_hybrid=hybrid_res["y_proba"],
    )

    trees_payload = export_model_trees(
        rf_hybrid=hybrid_res["model"],
        df_full=df_full,
        selected_features=ga_res["selected_features"],
        num_trees=NUM_EXPORTED_TREES,
    )

    payload: dict[str, Any] = {
        "metadata": {
            "judul": PROJECT_TITLE,
            "dataset": DATASET_NAME,
            "total_data": int(len(df_full)),
            "train_size": int(len(X_train)),
            "test_size": int(len(X_test)),
            "jumlah_fitur_awal": n_initial,
            "label_kelas": LABEL_KELAS_MAP,
            "parameter_ga": {
                "populasi": int(GA_CONFIG["population_size"]),
                "generasi": int(GA_CONFIG["generations"]),
                "crossover_rate": round(float(GA_CONFIG["crossover_rate"]), 4),
                "mutation_rate": round(float(GA_CONFIG["mutation_rate"]), 4),
            },
        },
        "baseline_rf": {
            "jumlah_fitur": int(baseline_res["n_features"]),
            "cv_accuracy": round(float(baseline_res["cv_mean"]), 4),
            "accuracy": round(float(baseline_res["accuracy"]), 4),
            "macro_precision": round(float(baseline_res["macro_precision"]), 4),
            "macro_recall": round(float(baseline_res["macro_recall"]), 4),
            "macro_f1": round(float(baseline_res["macro_f1"]), 4),
            "training_time_sec": round(float(baseline_res["fit_time_sec"]), 4),
            "confusion_matrix": [[int(x) for x in row] for row in baseline_res["confusion_matrix"].tolist()],
            "per_class_metrics": baseline_res["per_class_metrics"],
        },
        "hybrid_ga_rf": {
            "jumlah_fitur": n_selected,
            "reduksi_fitur_persen": reduksi_persen,
            "fitur_terpilih": list(ga_res["selected_features"]),
            "fitur_dieliminasi": list(ga_res["eliminated_features"]),
            "cv_accuracy": round(float(hybrid_res["cv_mean"]), 4),
            "accuracy": round(float(hybrid_res["accuracy"]), 4),
            "macro_precision": round(float(hybrid_res["macro_precision"]), 4),
            "macro_recall": round(float(hybrid_res["macro_recall"]), 4),
            "macro_f1": round(float(hybrid_res["macro_f1"]), 4),
            "training_time_sec": round(float(hybrid_res["fit_time_sec"]), 4),
            "confusion_matrix": [[int(x) for x in row] for row in hybrid_res["confusion_matrix"].tolist()],
            "per_class_metrics": hybrid_res["per_class_metrics"],
            "feature_importance": fi_hybrid_list,
        },
        "ga_history": ga_res["history"],
        "sampel_uji": sampel_uji_40,
        "model_trees_export": trees_payload,
    }

    json_output_path.parent.mkdir(parents=True, exist_ok=True)
    formatted_json = serialize_compact_json(payload, indent=2) + "\n"

    # Validasi ketat JSON sebelum ditulis ke disk
    json.loads(formatted_json)

    json_output_path.write_text(formatted_json, encoding="utf-8")
    size_kb = json_output_path.stat().st_size / 1024.0
    return size_kb


# ==============================================================================
# MODUL VISUALISASI 300 DPI (WEB FRONT-END ASSETS)
# ==============================================================================
def save_convergence_chart(history: list[dict[str, Any]], output_path: Path) -> None:
    """
    Menyimpan kurva konvergensi Best Fitness & Average Fitness per generasi
    ke web_frontend/assets/ga_konvergensi_fitness.png (300 DPI).
    """
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams["font.sans-serif"] = ["Segoe UI", "DejaVu Sans", "Arial"]

    generations = [row["generasi"] for row in history]
    best_fit = [row["best_fitness"] for row in history]
    avg_fit = [row["avg_fitness"] for row in history]
    num_feats = [row["best_num_features"] for row in history]

    fig, ax = plt.subplots(figsize=(9.6, 5.8), facecolor="white")
    ax.set_facecolor("white")

    ax.plot(
        generations,
        best_fit,
        marker="o",
        markersize=6.5,
        linewidth=2.6,
        color="#2563EB",
        label="Best Fitness (Individu Terbaik)",
        zorder=4,
    )
    ax.plot(
        generations,
        avg_fit,
        marker="s",
        markersize=5.5,
        linewidth=2.0,
        linestyle="--",
        color="#10B981",
        label="Average Fitness (Rata-rata Populasi)",
        zorder=3,
    )
    ax.fill_between(generations, avg_fit, best_fit, color="#93C5FD", alpha=0.18, zorder=2)

    # Anotasi titik penting: Generasi Awal (1), Titik Pertama Konvergensi Maksimum, dan Final (15)
    max_fit_val = max(best_fit)
    first_opt_idx = next(i for i, v in enumerate(best_fit) if np.isclose(v, max_fit_val, atol=1e-9))
    key_indices = sorted({0, first_opt_idx, len(generations) - 1})

    for rank_pos, idx in enumerate(key_indices):
        gen = generations[idx]
        b_val = best_fit[idx]
        k_feat = num_feats[idx]
        y_offset = 10 if (rank_pos % 2 == 0) else 24
        tag_prefix = "Awal" if idx == 0 else ("Final" if idx == len(generations) - 1 else f"Opt Gen-{gen}")
        ax.annotate(
            f"{tag_prefix}: {k_feat} fitur",
            xy=(gen, b_val),
            xytext=(0, y_offset),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="semibold",
            color="#1E3A8A",
            arrowprops={"arrowstyle": "-", "color": "#93C5FD", "lw": 0.8},
            bbox={"boxstyle": "round,pad=0.25", "facecolor": "#EFF6FF", "edgecolor": "#BFDBFE", "lw": 0.8},
        )

    y_min = min(avg_fit)
    y_max = max(best_fit)
    y_span = max(y_max - y_min, 0.015)
    ax.set_ylim(y_min - 0.18 * y_span, y_max + 0.34 * y_span)
    ax.set_xticks(generations)
    ax.set_xlabel("Generasi Evolusi (1 - 15)", fontsize=11, fontweight="semibold", color="#1E293B", labelpad=8)
    ax.set_ylabel("Skor Fitness (5-Fold CV Acc - Penalti Fitur)", fontsize=11, fontweight="semibold", color="#1E293B")

    ax.set_title(
        "Kurva Konvergensi Evolusi Genetic Algorithm (Seleksi Fitur)",
        fontsize=13.8,
        fontweight="bold",
        color="#0F172A",
        pad=22,
    )
    ax.text(
        0.5,
        1.02,
        f"Populasi: 20 | Generasi: {len(generations)} | Final Best Fitness: {best_fit[-1]:.4f} ({num_feats[-1]} Fitur Aktif)",
        transform=ax.transAxes,
        ha="center",
        va="bottom",
        fontsize=9.8,
        color="#475569",
    )

    ax.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=10)
    ax.grid(True, linestyle="--", alpha=0.55, color="#CBD5E1")
    sns.despine(ax=ax, top=True, right=True)

    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def save_side_by_side_cm_chart(
    baseline_res: dict[str, Any],
    hybrid_res: dict[str, Any],
    output_path: Path,
) -> None:
    """
    Menyimpan grafik perbandingan Confusion Matrix 4x4 berdampingan
    (Baseline RF vs Hybrid GA-RF) ke web_frontend/assets/cm_perbandingan.png (300 DPI).
    """
    sns.set_theme(style="white", context="notebook")
    plt.rcParams["font.sans-serif"] = ["Segoe UI", "DejaVu Sans", "Arial"]

    fig, axes = plt.subplots(1, 2, figsize=(15.2, 6.6), facecolor="white")
    x_tick_labels = [
        "0\nLow Cost",
        "1\nMedium Cost",
        "2\nHigh Cost",
        "3\nVery High Cost",
    ]

    panels = [
        {
            "ax": axes[0],
            "cm": baseline_res["confusion_matrix"],
            "title": f"Baseline Random Forest ({baseline_res['n_features']} Fitur Penuh)",
            "subtitle": (
                f"Accuracy: {baseline_res['accuracy'] * 100:.2f}% | "
                f"Macro F1: {baseline_res['macro_f1'] * 100:.2f}%"
            ),
            "cmap": "Blues",
        },
        {
            "ax": axes[1],
            "cm": hybrid_res["confusion_matrix"],
            "title": f"Hybrid GA-Random Forest ({hybrid_res['n_features']} Fitur Terpilih)",
            "subtitle": (
                f"Accuracy: {hybrid_res['accuracy'] * 100:.2f}% | "
                f"Macro F1: {hybrid_res['macro_f1'] * 100:.2f}%"
            ),
            "cmap": "Greens",
        },
    ]

    for panel in panels:
        ax = panel["ax"]
        cm = panel["cm"]
        ax.set_facecolor("white")

        row_sums = cm.sum(axis=1, keepdims=True)
        cm_pct = np.divide(cm, row_sums, out=np.zeros_like(cm, dtype=float), where=row_sums != 0) * 100.0

        annot_labels = np.empty(cm.shape, dtype=object)
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                annot_labels[i, j] = f"{cm[i, j]}\n({cm_pct[i, j]:.1f}%)"

        sns.heatmap(
            cm,
            annot=annot_labels,
            fmt="",
            cmap=panel["cmap"],
            cbar=True,
            square=True,
            linewidths=1.2,
            linecolor="white",
            xticklabels=x_tick_labels,
            yticklabels=KELAS_NAMES,
            cbar_kws={"shrink": 0.78, "label": "Jumlah Sampel Uji"},
            annot_kws={"size": 10, "weight": "bold"},
            ax=ax,
        )

        ax.set_title(panel["title"], fontsize=12.6, fontweight="bold", color="#0F172A", pad=22)
        ax.text(
            0.5,
            1.02,
            panel["subtitle"],
            transform=ax.transAxes,
            ha="center",
            va="bottom",
            fontsize=9.8,
            fontweight="medium",
            color="#334155",
        )
        ax.set_xlabel("Kelas Prediksi (Predicted Label)", fontsize=10.5, fontweight="semibold", color="#1E293B", labelpad=8)
        ax.set_ylabel("Kelas Aktual (True Label)", fontsize=10.5, fontweight="semibold", color="#1E293B", labelpad=8)
        ax.tick_params(axis="x", rotation=0, labelsize=9.2)
        ax.tick_params(axis="y", rotation=0, labelsize=9.2)

    fig.suptitle(
        "Perbandingan Confusion Matrix pada Data Uji (400 Sampel): Baseline RF vs Hybrid GA-RF",
        fontsize=14.5,
        fontweight="bold",
        color="#0F172A",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94], w_pad=2.8)
    fig.savefig(output_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def save_hybrid_feature_importance_chart(fi_series: pd.Series, output_path: Path) -> None:
    """
    Menyimpan grafik peringkat Feature Importance dari fitur terpilih hasil GA
    ke web_frontend/assets/feature_importance_hybrid.png (300 DPI).
    """
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams["font.sans-serif"] = ["Segoe UI", "DejaVu Sans", "Arial"]

    sorted_fi = fi_series.sort_values(ascending=True)
    n_sel = len(sorted_fi)
    fig_height = max(5.2, 0.42 * n_sel + 1.8)

    fig, ax = plt.subplots(figsize=(9.4, fig_height), facecolor="white")
    ax.set_facecolor("white")

    values = sorted_fi.to_numpy()
    y_pos = np.arange(n_sel)

    cmap = plt.get_cmap("YlGnBu")
    norm_vals = np.linspace(0.42, 0.88, n_sel)
    colors = [cmap(v) for v in norm_vals]

    ax.barh(
        y_pos,
        values,
        height=0.65,
        color=colors,
        edgecolor="#1E293B",
        linewidth=0.6,
        zorder=3,
    )

    max_val = max(values.max(), 0.1)
    ax.set_xlim(0, max_val * 1.22)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(sorted_fi.index, fontsize=10, fontweight="semibold", color="#1E293B")
    ax.set_xlabel("Skor Gini Importance", fontsize=11, fontweight="semibold", color="#1E293B", labelpad=8)

    ax.set_title(
        f"Peringkat Feature Importance pada Model Hybrid GA-RF ({n_sel} Fitur Terpilih)",
        fontsize=13.2,
        fontweight="bold",
        color="#0F172A",
        pad=20,
    )
    ax.text(
        0.5,
        1.02,
        f"Reduksi Dimensi: {20 - n_sel} Fitur Kurang Relevan Berhasil Dieliminasi oleh Genetic Algorithm",
        transform=ax.transAxes,
        ha="center",
        va="bottom",
        fontsize=9.6,
        color="#475569",
    )

    for idx, val in enumerate(values):
        ax.text(
            val + (max_val * 0.015),
            idx,
            f"{val:.4f} ({val * 100:.1f}%)",
            va="center",
            ha="left",
            fontsize=9.2,
            fontweight="bold",
            color="#0F172A",
        )

    ax.xaxis.grid(True, linestyle="--", alpha=0.55, color="#CBD5E1", zorder=0)
    ax.yaxis.grid(False)
    sns.despine(ax=ax, top=True, right=True)

    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# ==============================================================================
# PELAPORAN PERBANDINGAN TERMINAL & PIPELINE UTAMA
# ==============================================================================
def print_comparison_summary(
    baseline_res: dict[str, Any],
    hybrid_res: dict[str, Any],
    ga_res: dict[str, Any],
) -> None:
    """Mencetak tabel perbandingan lengkap Baseline RF vs Hybrid GA-RF di terminal."""
    print("\n" + "=" * 82)
    print("RINGKASAN PERBANDINGAN EKSPERIMEN: BASELINE RF vs HYBRID GA-RF")
    print("=" * 82)

    feat_diff = hybrid_res["n_features"] - baseline_res["n_features"]
    reduction_pct = ((baseline_res["n_features"] - hybrid_res["n_features"]) / baseline_res["n_features"]) * 100.0

    comparison_df = pd.DataFrame([
        {
            "Metrik Evaluasi": "Jumlah Fitur Aktif",
            "Baseline RF (20 Fitur)": f"{baseline_res['n_features']} fitur",
            "Hybrid GA-RF (Seleksi GA)": f"{hybrid_res['n_features']} fitur",
            "Selisih / Perubahan": f"{feat_diff:+d} fitur (-{reduction_pct:.1f}%)",
        },
        {
            "Metrik Evaluasi": "5-Fold CV Accuracy (Train)",
            "Baseline RF (20 Fitur)": f"{baseline_res['cv_mean'] * 100:.2f}%",
            "Hybrid GA-RF (Seleksi GA)": f"{hybrid_res['cv_mean'] * 100:.2f}%",
            "Selisih / Perubahan": f"{(hybrid_res['cv_mean'] - baseline_res['cv_mean']) * 100:+.2f}%",
        },
        {
            "Metrik Evaluasi": "Test Accuracy (400 Sampel)",
            "Baseline RF (20 Fitur)": f"{baseline_res['accuracy'] * 100:.2f}%",
            "Hybrid GA-RF (Seleksi GA)": f"{hybrid_res['accuracy'] * 100:.2f}%",
            "Selisih / Perubahan": f"{(hybrid_res['accuracy'] - baseline_res['accuracy']) * 100:+.2f}%",
        },
        {
            "Metrik Evaluasi": "Macro Precision (Test)",
            "Baseline RF (20 Fitur)": f"{baseline_res['macro_precision'] * 100:.2f}%",
            "Hybrid GA-RF (Seleksi GA)": f"{hybrid_res['macro_precision'] * 100:.2f}%",
            "Selisih / Perubahan": f"{(hybrid_res['macro_precision'] - baseline_res['macro_precision']) * 100:+.2f}%",
        },
        {
            "Metrik Evaluasi": "Macro Recall (Test)",
            "Baseline RF (20 Fitur)": f"{baseline_res['macro_recall'] * 100:.2f}%",
            "Hybrid GA-RF (Seleksi GA)": f"{hybrid_res['macro_recall'] * 100:.2f}%",
            "Selisih / Perubahan": f"{(hybrid_res['macro_recall'] - baseline_res['macro_recall']) * 100:+.2f}%",
        },
        {
            "Metrik Evaluasi": "Macro F1-Score (Test)",
            "Baseline RF (20 Fitur)": f"{baseline_res['macro_f1'] * 100:.2f}%",
            "Hybrid GA-RF (Seleksi GA)": f"{hybrid_res['macro_f1'] * 100:.2f}%",
            "Selisih / Perubahan": f"{(hybrid_res['macro_f1'] - baseline_res['macro_f1']) * 100:+.2f}%",
        },
        {
            "Metrik Evaluasi": "Waktu Pelatihan Model (fit)",
            "Baseline RF (20 Fitur)": f"{baseline_res['fit_time_sec']:.4f} detik",
            "Hybrid GA-RF (Seleksi GA)": f"{hybrid_res['fit_time_sec']:.4f} detik",
            "Selisih / Perubahan": f"{hybrid_res['fit_time_sec'] - baseline_res['fit_time_sec']:+.4f} detik",
        },
    ])

    print(comparison_df.to_string(index=False))
    print(f"\nCatatan: Waktu pencarian fitur offline oleh GA = {ga_res['ga_time_sec']:.2f} detik.")

    print("\n" + "-" * 82)
    print(f"DAFTAR FITUR TERPILIH OLEH GA ({len(ga_res['selected_features'])} FITUR):")
    print("-" * 82)
    fi_hybrid: pd.Series = hybrid_res["feature_importances"]
    sel_table = pd.DataFrame({
        "Peringkat": range(1, len(fi_hybrid) + 1),
        "Fitur Terpilih": fi_hybrid.index,
        "Gini Importance": fi_hybrid.values.round(4),
        "Kontribusi (%)": (fi_hybrid.values * 100.0).round(2),
    })
    print(sel_table.to_string(index=False))

    print("\n" + "-" * 82)
    print(f"DAFTAR FITUR DIELIMINASI OLEH GA ({len(ga_res['eliminated_features'])} FITUR):")
    print("-" * 82)
    if ga_res["eliminated_features"]:
        print(", ".join(ga_res["eliminated_features"]))
    else:
        print("(Tidak ada fitur yang dieliminasi)")

    print("\n" + "-" * 82)
    print("CLASSIFICATION REPORT - HYBRID GA-RANDOM FOREST (DATA UJI 400 SAMPEL)")
    print("-" * 82)
    print(hybrid_res["classification_report"].rstrip())


def print_bab4_bab5_report(
    baseline_res: dict[str, Any],
    hybrid_res: dict[str, Any],
    ga_res: dict[str, Any],
) -> None:
    """
    Mencetak blok ringkasan terformat yang siap disalin langsung ke dokumen
    Laporan Tugas Besar (BAB IV Hasil & Pembahasan serta BAB V Kesimpulan).
    """
    n_init = int(baseline_res["n_features"])
    n_sel = int(hybrid_res["n_features"])
    n_elim = n_init - n_sel
    red_pct = ((n_init - n_sel) / n_init) * 100.0

    history = ga_res["history"]
    max_fit = max(row["best_fitness"] for row in history)
    conv_gen = next(row["generasi"] for row in history if np.isclose(row["best_fitness"], max_fit, atol=1e-9))

    print("\n" + "=" * 82)
    print("FORMAT SIAP SALIN UNTUK LAPORAN WORD (BAB IV & BAB V)")
    print("=" * 82)

    # 1. Ringkasan Seleksi Fitur (BAB IV.2)
    print("\n[A] RINGKASAN SELEKSI FITUR GENETIC ALGORITHM (BAB IV)")
    print("-" * 82)
    print(f"- Jumlah Fitur Awal        : {n_init} fitur")
    print(f"- Jumlah Fitur Terpilih    : {n_sel} fitur")
    print(f"- Jumlah Fitur Dieliminasi : {n_elim} fitur")
    print(f"- Persentase Reduksi Fitur : {red_pct:.2f}%")
    print(f"- Skor Fitness Terbaik     : {ga_res['best_fitness']:.4f} (konvergen mulai Generasi ke-{conv_gen})")
    print(f"- Fitur Terpilih ({n_sel})      : {', '.join(ga_res['selected_features'])}")
    print(
        f"- Fitur Dieliminasi ({n_elim})   : "
        f"{', '.join(ga_res['eliminated_features']) if ga_res['eliminated_features'] else '-'}"
    )

    # 2. Perbandingan Metrik Utama Baseline vs Hybrid (Tabel 4.2)
    print("\n[B] TABEL 4.2 — PERBANDINGAN PERFORMA BASELINE RF vs HYBRID GA-RF")
    print("    (Format Tab-Separated: salin & gunakan 'Convert Text to Table' di Word)")
    print("-" * 82)
    print("Metrik Evaluasi\tBaseline RF (20 Fitur)\tHybrid GA-RF\tSelisih")
    rows_4_2 = [
        (
            "5-Fold CV Accuracy",
            f"{baseline_res['cv_mean'] * 100:.2f}% ({baseline_res['cv_mean']:.4f})",
            f"{hybrid_res['cv_mean'] * 100:.2f}% ({hybrid_res['cv_mean']:.4f})",
            f"{(hybrid_res['cv_mean'] - baseline_res['cv_mean']) * 100:+.2f}%",
        ),
        (
            "Test Accuracy",
            f"{baseline_res['accuracy'] * 100:.2f}% ({baseline_res['accuracy']:.4f})",
            f"{hybrid_res['accuracy'] * 100:.2f}% ({hybrid_res['accuracy']:.4f})",
            f"{(hybrid_res['accuracy'] - baseline_res['accuracy']) * 100:+.2f}%",
        ),
        (
            "Macro Precision",
            f"{baseline_res['macro_precision'] * 100:.2f}% ({baseline_res['macro_precision']:.4f})",
            f"{hybrid_res['macro_precision'] * 100:.2f}% ({hybrid_res['macro_precision']:.4f})",
            f"{(hybrid_res['macro_precision'] - baseline_res['macro_precision']) * 100:+.2f}%",
        ),
        (
            "Macro Recall",
            f"{baseline_res['macro_recall'] * 100:.2f}% ({baseline_res['macro_recall']:.4f})",
            f"{hybrid_res['macro_recall'] * 100:.2f}% ({hybrid_res['macro_recall']:.4f})",
            f"{(hybrid_res['macro_recall'] - baseline_res['macro_recall']) * 100:+.2f}%",
        ),
        (
            "Macro F1-Score",
            f"{baseline_res['macro_f1'] * 100:.2f}% ({baseline_res['macro_f1']:.4f})",
            f"{hybrid_res['macro_f1'] * 100:.2f}% ({hybrid_res['macro_f1']:.4f})",
            f"{(hybrid_res['macro_f1'] - baseline_res['macro_f1']) * 100:+.2f}%",
        ),
        (
            "Jumlah Fitur",
            f"{n_init} fitur",
            f"{n_sel} fitur",
            f"-{n_elim} fitur (-{red_pct:.2f}%)",
        ),
        (
            "Waktu Pelatihan",
            f"{baseline_res['fit_time_sec']:.4f} detik",
            f"{hybrid_res['fit_time_sec']:.4f} detik",
            f"{hybrid_res['fit_time_sec'] - baseline_res['fit_time_sec']:+.4f} detik",
        ),
    ]
    for metric_name, b_val, h_val, d_val in rows_4_2:
        print(f"{metric_name}\t{b_val}\t{h_val}\t{d_val}")

    # 3. Tabel 4.3 Metrik Per Kelas 0-3 (Baseline RF & Hybrid GA-RF)
    print("\n[C] TABEL 4.3 — METRIK PRECISION, RECALL, DAN F1-SCORE PER KELAS (0–3)")
    print("-" * 82)
    print(
        "Kelas Harga\t"
        "Base Precision\tBase Recall\tBase F1\t"
        "Hybrid Precision\tHybrid Recall\tHybrid F1\tSupport"
    )
    for b_cls, h_cls in zip(baseline_res["per_class_metrics"], hybrid_res["per_class_metrics"]):
        cls_title = f"Kelas {h_cls['kelas']} ({h_cls['label']})"
        print(
            f"{cls_title}\t"
            f"{b_cls['precision'] * 100:.2f}%\t{b_cls['recall'] * 100:.2f}%\t{b_cls['f1'] * 100:.2f}%\t"
            f"{h_cls['precision'] * 100:.2f}%\t{h_cls['recall'] * 100:.2f}%\t{h_cls['f1'] * 100:.2f}%\t"
            f"{h_cls['support']}"
        )
    print(
        f"Rata-rata Makro\t"
        f"{baseline_res['macro_precision'] * 100:.2f}%\t"
        f"{baseline_res['macro_recall'] * 100:.2f}%\t"
        f"{baseline_res['macro_f1'] * 100:.2f}%\t"
        f"{hybrid_res['macro_precision'] * 100:.2f}%\t"
        f"{hybrid_res['macro_recall'] * 100:.2f}%\t"
        f"{hybrid_res['macro_f1'] * 100:.2f}%\t"
        f"400"
    )

    # 4. Draf Narasi Kesimpulan Kuantitatif (BAB V)
    acc_diff_pp = (hybrid_res["accuracy"] - baseline_res["accuracy"]) * 100.0
    rel_word = (
        f"meningkatkan akurasi uji sebesar {acc_diff_pp:+.2f} poin persentase"
        if acc_diff_pp > 0
        else (
            "mempertahankan akurasi uji yang setara"
            if np.isclose(acc_diff_pp, 0.0)
            else f"menjaga akurasi uji tetap kompetitif ({acc_diff_pp:+.2f} poin persentase)"
        )
    )
    top3_feats = ", ".join(hybrid_res["feature_importances"].head(3).index.tolist())

    print("\n[D] DRAF NARASI KESIMPULAN SIAP SALIN (BAB V)")
    print("-" * 82)
    print(
        f"1. Integrasi metode Sequential Hybrid Genetic Algorithm - Random Forest (GA-RF) berhasil "
        f"mereduksi dimensi fitur spesifikasi smartphone sebesar {red_pct:.2f}% (dari {n_init} fitur "
        f"menjadi {n_sel} fitur terpilih, mengeliminasi {n_elim} fitur redundan).\n"
        f"2. Pada pengujian 400 sampel data uji terstratifikasi, model Hybrid GA-RF mencapai akurasi "
        f"sebesar {hybrid_res['accuracy'] * 100:.2f}% dan Macro F1-Score sebesar {hybrid_res['macro_f1'] * 100:.2f}%, "
        f"{rel_word} dibandingkan Baseline Random Forest 20 fitur "
        f"(akurasi {baseline_res['accuracy'] * 100:.2f}%, Macro F1-Score {baseline_res['macro_f1'] * 100:.2f}%).\n"
        f"3. Tiga fitur spesifikasi dengan kontribusi Gini Importance tertinggi dalam penentuan kelas harga "
        f"smartphone adalah {top3_feats}."
    )


def run_hybrid_pipeline() -> dict[str, Any]:
    """Menjalankan keseluruhan pipeline Sequential Hybrid GA-RF hingga ekspor PNG & JSON Bridge."""
    project_root, dataset_path, assets_dir, json_output_path = get_project_paths()

    print("=" * 82)
    print("SEQUENTIAL HYBRID GENETIC ALGORITHM - RANDOM FOREST (GA-RF)")
    print("=" * 82)
    print(f"Lokasi Dataset : {dataset_path}")

    # 1. Pembagian data identik dengan Baseline (80% Latih : 20% Uji, Stratified, seed=42)
    df_full, X_train, X_test, y_train, y_test = load_and_split_data(dataset_path)
    cv_splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    print(f"Data Latih     : {X_train.shape[0]} sampel x {X_train.shape[1]} fitur")
    print(f"Data Uji       : {X_test.shape[0]} sampel  x {X_test.shape[1]} fitur")

    # 2. Evaluasi ulang Baseline RF (20 fitur penuh) sebagai pembanding langsung
    print("\n[Tahap 1/5] Mengevaluasi Baseline Random Forest (20 fitur penuh)...")
    baseline_res = train_and_evaluate_rf(X_train, X_test, y_train, y_test, cv_splitter)
    print(
        f"            -> Baseline Test Accuracy: {baseline_res['accuracy'] * 100:.2f}% | "
        f"5-Fold CV: {baseline_res['cv_mean'] * 100:.2f}%"
    )

    # 3. Jalankan Genetic Algorithm untuk Seleksi Fitur pada Data Latih
    print("\n[Tahap 2/5] Menjalankan Seleksi Fitur menggunakan Genetic Algorithm...")
    ga_res = run_genetic_algorithm(X_train, y_train, cv_splitter, GA_CONFIG)

    # 4. Latih & evaluasi model final Hybrid GA-RF hanya pada subset fitur terpilih
    print("\n[Tahap 3/5] Melatih & mengevaluasi model final Hybrid GA-RF pada subset fitur terbaik...")
    selected_cols = ga_res["selected_features"]
    X_train_sel = X_train[selected_cols]
    X_test_sel = X_test[selected_cols]
    hybrid_res = train_and_evaluate_rf(X_train_sel, X_test_sel, y_train, y_test, cv_splitter)

    # 5. Cetak tabel perbandingan lengkap ke terminal
    print_comparison_summary(baseline_res, hybrid_res, ga_res)

    # 6. Simpan ketiga grafik resolusi tinggi (300 DPI) ke web_frontend/assets/
    print("\n" + "=" * 82)
    print("[Tahap 4/5] MENYIMPAN GRAFIK HASIL EKSPERIMEN (300 DPI)")
    print("=" * 82)
    assets_dir.mkdir(parents=True, exist_ok=True)

    conv_path = assets_dir / "ga_konvergensi_fitness.png"
    cm_comp_path = assets_dir / "cm_perbandingan.png"
    fi_hybrid_path = assets_dir / "feature_importance_hybrid.png"

    save_convergence_chart(ga_res["history"], conv_path)
    print(f"[SUKSES] Tersimpan: {conv_path.relative_to(project_root)}")

    save_side_by_side_cm_chart(baseline_res, hybrid_res, cm_comp_path)
    print(f"[SUKSES] Tersimpan: {cm_comp_path.relative_to(project_root)}")

    save_hybrid_feature_importance_chart(hybrid_res["feature_importances"], fi_hybrid_path)
    print(f"[SUKSES] Tersimpan: {fi_hybrid_path.relative_to(project_root)}")

    # 7. Ekspor hasil lengkap & 25 pohon keputusan ke web_frontend/data_hasil.json
    print("\n" + "=" * 82)
    print("[Tahap 5/5] EKSPOR STATIC JSON BRIDGE (web_frontend/data_hasil.json)")
    print("=" * 82)
    size_kb = build_and_save_json_bridge(
        df_full=df_full,
        X_train=X_train,
        X_test=X_test,
        y_test=y_test,
        baseline_res=baseline_res,
        hybrid_res=hybrid_res,
        ga_res=ga_res,
        json_output_path=json_output_path,
    )
    print(f"[SUKSES] Tersimpan: {json_output_path.relative_to(project_root)}")
    print(f"         Ukuran File : {size_kb:.2f} KB (< 1 MB, Valid JSON, 40 Sampel Uji + {NUM_EXPORTED_TREES} Decision Trees)")

    # 8. Cetak ringkasan terformat siap salin untuk laporan Word BAB IV & BAB V
    print_bab4_bab5_report(baseline_res, hybrid_res, ga_res)

    print("\n" + "=" * 82)
    print("SELURUH PIPELINE HYBRID GA-RF & EKSPOR JSON SELESAI DENGAN SUKSES!")
    print("=" * 82)

    return {
        "ga_config": GA_CONFIG,
        "baseline": baseline_res,
        "ga": ga_res,
        "hybrid": hybrid_res,
    }


if __name__ == "__main__":
    run_hybrid_pipeline()
