"""Skrip utama pipeline Analisis Sentimen Ulasan Pengguna GTA VI menggunakan SVM (Non-ANN).

Pipeline lengkap yang dijalankan secara berurutan:
1. Exploratory Data Analysis (EDA):
   - Memuat ``data/reviews.csv``, mendeteksi otomatis kolom teks & skor/rating.
   - Menangani missing values dan duplikasi data.
   - Menyimpan grafik distribusi rating awal ke ``results/01_rating_distribution.png`` (300 DPI).
2. Pelabelan Sentimen (Sentiment Labeling):
   - Mengonversi skor menjadi label kategorikal otomatis berdasarkan skala rating.
   - Mendeteksi ketidakseimbangan kelas (class imbalance).
   - Menyimpan grafik distribusi sentimen ke ``results/02_sentiment_distribution.png`` (300 DPI).
3. Text Preprocessing (``src/preprocessing.py``):
   - Case folding, hapus URL/HTML/tanda baca/angka/karakter khusus, tokenization,
     stopwords removal (NLTK + Scikit-Learn), dan lemmatization (WordNetLemmatizer).
   - Menyimpan dataset bersih ke ``data/cleaned_reviews.csv`` dan 5 sampel ke
     ``results/preprocessing_samples.csv``.
4. Ekstraksi Fitur (TF-IDF) & Pembagian Data (80/20 Stratified Split):
   - ``train_test_split(..., test_size=0.2, stratify=y, random_state=42)``.
   - ``TfidfVectorizer(max_features=5000, ngram_range=(1, 2))`` fit hanya pada data latih.
5. Pemodelan SVM Non-ANN (``sklearn.svm.SVC``):
   - Model 1: SVM Kernel Linear (``kernel='linear'``, ``C=1.0``)
   - Model 2: SVM Kernel RBF (``kernel='rbf'``, ``C=1.0``, ``gamma='scale'``)
   - Otomatis menggunakan ``class_weight='balanced'`` apabila dataset imbalanced.
6. Evaluasi & Visualisasi 300 DPI (``results/``):
   - ``results/evaluation_metrics.txt``
   - ``results/model_comparison.csv``
   - ``results/03_confusion_matrix_comparison.png``
   - ``results/04_wordcloud_positif.png``, ``results/04_wordcloud_negatif.png``,
     dan ``results/04_wordcloud_netral.png`` (jika 3 kelas).
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib

# Gunakan backend non-interaktif hanya saat dijalankan di luar Jupyter/IPython
if "ipykernel" not in sys.modules and "IPython" not in sys.modules:
    matplotlib.use("Agg")

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from wordcloud import WordCloud

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocessing import (
    CLEANED_DATA_PATH,
    RAW_DATA_PATH,
    RESULTS_DIR,
    SAMPLES_OUTPUT_PATH,
    filter_english_reviews,
    handle_missing_and_duplicates,
    inspect_and_detect_columns,
    label_sentiment_from_score,
    load_raw_data,
    preprocess_dataframe,
    save_cleaned_data,
    save_preprocessing_samples,
)

RANDOM_STATE = 42
FIGURE_DPI = 300
TEST_SIZE = 0.20
TFIDF_MAX_FEATURES = 5000
TFIDF_NGRAM_RANGE = (1, 2)

SENTIMENT_ORDER = ["Negatif", "Netral", "Positif"]
SENTIMENT_COLORS = {
    "Negatif": "#D64541",
    "Netral": "#F39C12",
    "Positif": "#27AE60",
}
WORDCLOUD_COLORMAPS = {
    "Positif": "YlGn",
    "Negatif": "Reds",
    "Netral": "YlOrBr",
}

sns.set_theme(style="whitegrid", font_scale=1.05)


def _score_to_color(score_val: float) -> str:
    """Memberikan warna bar rating sesuai kategori sentimen pada skala 0–10."""
    if score_val >= 7:
        return SENTIMENT_COLORS["Positif"]
    elif score_val >= 5:
        return SENTIMENT_COLORS["Netral"]
    else:
        return SENTIMENT_COLORS["Negatif"]


def plot_rating_distribution(
    df: pd.DataFrame,
    score_col: str,
    output_path: Path = RESULTS_DIR / "01_rating_distribution.png",
) -> Path:
    """Membuat dan menyimpan grafik distribusi skor/rating awal (300 DPI)."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    counts = df[score_col].value_counts().sort_index()
    total = int(counts.sum())
    labels = [f"{int(k)}" if float(k).is_integer() else f"{k:g}" for k in counts.index]
    bar_colors = [_score_to_color(float(k)) for k in counts.index]

    fig, ax = plt.subplots(figsize=(11, 6))
    bars = ax.bar(labels, counts.values, color=bar_colors, edgecolor="#2C3E50", linewidth=0.8)

    y_max = int(counts.max())
    ax.set_ylim(0, y_max * 1.18)

    for bar, count in zip(bars, counts.values):
        pct = (count / total) * 100.0
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + y_max * 0.015,
            f"{count:,}\n({pct:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
            color="#2C3E50",
        )

    ax.set_title(
        "Distribusi Skor / Rating Awal Ulasan Pengguna GTA VI (Bahasa Inggris)",
        fontsize=14,
        fontweight="bold",
        pad=14,
    )
    ax.set_xlabel(f"Skor / Rating Pengguna (Kolom: {score_col})", fontsize=11, fontweight="bold")
    ax.set_ylabel("Jumlah Ulasan", fontsize=11, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    ax.grid(axis="x", visible=False)
    sns.despine(ax=ax, top=True, right=True)

    legend_handles = [
        mpatches.Patch(color=SENTIMENT_COLORS["Negatif"], label="Zona Negatif (0–4)"),
        mpatches.Patch(color=SENTIMENT_COLORS["Netral"], label="Zona Netral (5–6)"),
        mpatches.Patch(color=SENTIMENT_COLORS["Positif"], label="Zona Positif (7–10)"),
    ]
    ax.legend(handles=legend_handles, title="Kategori Sentimen", frameon=True, loc="upper center")

    fig.tight_layout()
    fig.savefig(output_path, dpi=FIGURE_DPI, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_sentiment_distribution(
    df: pd.DataFrame,
    sentiment_col: str = "sentiment",
    rule_desc: str = "",
    output_path: Path = RESULTS_DIR / "02_sentiment_distribution.png",
) -> Path:
    """Membuat dan menyimpan grafik distribusi kelas sentimen (300 DPI)."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    present_classes = [c for c in SENTIMENT_ORDER if c in df[sentiment_col].unique()]
    counts = df[sentiment_col].value_counts().reindex(present_classes)
    total = int(counts.sum())
    colors = [SENTIMENT_COLORS.get(c, "#3498DB") for c in present_classes]

    fig, (ax_bar, ax_pie) = plt.subplots(1, 2, figsize=(13, 5.6), gridspec_kw={"width_ratios": [1.25, 1.0]})

    # Subplot 1: Bar Chart
    bars = ax_bar.bar(present_classes, counts.values, color=colors, edgecolor="#2C3E50", width=0.58)
    y_max = int(counts.max())
    ax_bar.set_ylim(0, y_max * 1.18)

    for bar, count in zip(bars, counts.values):
        pct = (count / total) * 100.0
        ax_bar.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + y_max * 0.02,
            f"{count:,}\n({pct:.2f}%)",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
            color="#2C3E50",
        )

    ax_bar.set_title("Jumlah Ulasan per Kelas Sentimen", fontsize=12.5, fontweight="bold", pad=10)
    ax_bar.set_xlabel("Kategori Sentimen", fontsize=11, fontweight="bold")
    ax_bar.set_ylabel("Jumlah Ulasan", fontsize=11, fontweight="bold")
    ax_bar.grid(axis="y", linestyle="--", alpha=0.5)
    ax_bar.grid(axis="x", visible=False)
    sns.despine(ax=ax_bar, top=True, right=True)

    # Subplot 2: Donut Chart
    wedges, texts, autotexts = ax_pie.pie(
        counts.values,
        labels=present_classes,
        colors=colors,
        autopct="%1.2f%%",
        startangle=140,
        pctdistance=0.76,
        wedgeprops={"width": 0.45, "edgecolor": "white", "linewidth": 2},
        textprops={"fontsize": 10.5, "fontweight": "bold"},
    )
    for autotext in autotexts:
        autotext.set_color("white")
        autotext.set_fontsize(9.5)
        autotext.set_fontweight("bold")

    ax_pie.text(
        0,
        0,
        f"Total\n{total:,}",
        ha="center",
        va="center",
        fontsize=11.5,
        fontweight="bold",
        color="#2C3E50",
    )
    ax_pie.set_title("Proporsi Kelas Sentimen", fontsize=12.5, fontweight="bold", pad=10)

    suptitle = "Distribusi Kelas Sentimen Ulasan Pengguna GTA VI (Bahasa Inggris)"
    fig.suptitle(suptitle, fontsize=14.5, fontweight="bold", y=1.01)
    if rule_desc:
        fig.text(
            0.5,
            -0.01,
            f"Aturan Pelabelan: {rule_desc}",
            ha="center",
            fontsize=9.5,
            style="italic",
            color="#555555",
        )

    fig.tight_layout()
    fig.savefig(output_path, dpi=FIGURE_DPI, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_confusion_matrices(
    results_map: Dict[str, Dict[str, Any]],
    class_labels: List[str],
    output_path: Path = RESULTS_DIR / "03_confusion_matrix_comparison.png",
) -> Path:
    """Membuat dan menyimpan perbandingan Confusion Matrix Linear vs RBF (300 DPI)."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    model_names = list(results_map.keys())
    fig, axes = plt.subplots(1, len(model_names), figsize=(14, 6))
    if len(model_names) == 1:
        axes = [axes]

    cmaps = ["Blues", "Purples"]

    for idx, (ax, model_name) in enumerate(zip(axes, model_names)):
        res = results_map[model_name]
        cm = res["confusion_matrix"]

        # Format isi kotak heatmap menjadi: jumlah data + persentase per baris aktual
        annot_rows = []
        for row in cm:
            row_total = row.sum()
            formatted_row = []
            for count in row:
                pct = (count / row_total * 100.0) if row_total > 0 else 0.0
                formatted_row.append(f"{count:,}\n({pct:.1f}%)")
            annot_rows.append(formatted_row)
        annot = np.array(annot_rows)

        sns.heatmap(
            cm,
            annot=annot,
            fmt="",
            cmap=cmaps[idx % len(cmaps)],
            xticklabels=class_labels,
            yticklabels=class_labels,
            cbar=True,
            linewidths=0.8,
            linecolor="white",
            square=True,
            annot_kws={"size": 10, "fontweight": "bold"},
            ax=ax,
        )

        ax.set_title(
            f"{model_name}\n"
            f"Accuracy: {res['accuracy'] * 100:.2f}% | "
            f"Macro-F1: {res['f1_macro'] * 100:.2f}% | "
            f"Weighted-F1: {res['f1_weighted'] * 100:.2f}%",
            fontsize=11,
            fontweight="bold",
            pad=12,
        )
        ax.set_xlabel("Prediksi Sentimen", fontsize=11, fontweight="bold")
        ax.set_ylabel("Sentimen Aktual", fontsize=11, fontweight="bold")

    fig.suptitle(
        "Perbandingan Confusion Matrix: SVM Kernel Linear vs SVM Kernel RBF",
        fontsize=14,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(output_path, dpi=FIGURE_DPI, bbox_inches="tight")
    plt.close(fig)
    return output_path


def generate_wordclouds(
    df: pd.DataFrame,
    text_col: str = "cleaned_text",
    sentiment_col: str = "sentiment",
    output_dir: Path = RESULTS_DIR,
) -> Dict[str, Path]:
    """Membuat dan menyimpan WordCloud (300 DPI) untuk setiap kategori sentimen."""
    output_dir.mkdir(parents=True, exist_ok=True)
    saved_paths: Dict[str, Path] = {}

    class_file_map = {
        "Positif": output_dir / "04_wordcloud_positif.png",
        "Negatif": output_dir / "04_wordcloud_negatif.png",
        "Netral": output_dir / "04_wordcloud_netral.png",
    }

    for sentiment_label, out_path in class_file_map.items():
        subset = df[df[sentiment_col] == sentiment_label]
        if subset.empty:
            continue

        corpus = " ".join(subset[text_col].astype(str).tolist()).strip()
        if not corpus:
            continue

        # Batasi rentang warna colormap (0.45–0.95) agar teks tidak terlalu pudar di latar putih
        cmap = plt.get_cmap(WORDCLOUD_COLORMAPS.get(sentiment_label, "viridis"))

        def _high_contrast_color(word, font_size, position, orientation, random_state=None, cmap_obj=cmap, **kwargs):
            shade = random_state.uniform(0.45, 0.95) if random_state is not None else 0.7
            r, g, b, _ = cmap_obj(shade)
            return f"rgb({int(r * 255)}, {int(g * 255)}, {int(b * 255)})"

        wc = WordCloud(
            width=1600,
            height=900,
            background_color="white",
            color_func=_high_contrast_color,
            max_words=150,
            collocations=False,
            prefer_horizontal=0.85,
            min_font_size=12,
            random_state=RANDOM_STATE,
        ).generate(corpus)

        fig, ax = plt.subplots(figsize=(12, 6.75))
        ax.imshow(wc, interpolation="bilinear")
        ax.axis("off")
        ax.set_title(
            f"WordCloud Ulasan Sentimen {sentiment_label} GTA VI (n = {len(subset):,} ulasan)",
            fontsize=14,
            fontweight="bold",
            pad=12,
            color="#2C3E50",
        )
        fig.tight_layout()
        fig.savefig(out_path, dpi=FIGURE_DPI, bbox_inches="tight")
        plt.close(fig)
        saved_paths[sentiment_label] = out_path

    return saved_paths


def train_and_evaluate_svm(
    X_train_tfidf: Any,
    X_test_tfidf: Any,
    y_train: pd.Series,
    y_test: pd.Series,
    class_labels: List[str],
    class_weight: Optional[str] = "balanced",
) -> Tuple[Dict[str, Dict[str, Any]], pd.DataFrame]:
    """Melatih dan mengevaluasi dua variasi model SVC non-ANN (Linear vs RBF)."""
    model_specs = [
        (
            "SVM Kernel Linear",
            {
                "kernel": "linear",
                "C": 1.0,
                "gamma": "N/A",
                "class_weight": class_weight,
            },
            SVC(
                kernel="linear",
                C=1.0,
                class_weight=class_weight,
                random_state=RANDOM_STATE,
                cache_size=1000,
            ),
        ),
        (
            "SVM Kernel RBF",
            {
                "kernel": "rbf",
                "C": 1.0,
                "gamma": "scale",
                "class_weight": class_weight,
            },
            SVC(
                kernel="rbf",
                C=1.0,
                gamma="scale",
                class_weight=class_weight,
                random_state=RANDOM_STATE,
                cache_size=1000,
            ),
        ),
    ]

    results_map: Dict[str, Dict[str, Any]] = {}
    comparison_rows: List[Dict[str, Any]] = []

    for model_name, params, clf in model_specs:
        print(f"\n[TRAINING] Melatih {model_name} (params={params})...")
        t0 = time.perf_counter()
        clf.fit(X_train_tfidf, y_train)
        train_time = time.perf_counter() - t0

        t1 = time.perf_counter()
        y_pred = clf.predict(X_test_tfidf)
        infer_time = time.perf_counter() - t1

        acc = float(accuracy_score(y_test, y_pred))
        prec_macro, rec_macro, f1_macro, _ = precision_recall_fscore_support(
            y_test, y_pred, average="macro", zero_division=0
        )
        prec_weighted, rec_weighted, f1_weighted, _ = precision_recall_fscore_support(
            y_test, y_pred, average="weighted", zero_division=0
        )
        cls_report = classification_report(
            y_test, y_pred, labels=class_labels, digits=4, zero_division=0
        )
        cm = confusion_matrix(y_test, y_pred, labels=class_labels)
        total_sv = int(np.sum(clf.n_support_))

        results_map[model_name] = {
            "model": clf,
            "params": params,
            "y_pred": y_pred,
            "accuracy": acc,
            "precision_macro": float(prec_macro),
            "recall_macro": float(rec_macro),
            "f1_macro": float(f1_macro),
            "precision_weighted": float(prec_weighted),
            "recall_weighted": float(rec_weighted),
            "f1_weighted": float(f1_weighted),
            "classification_report": cls_report,
            "confusion_matrix": cm,
            "train_time_sec": train_time,
            "infer_time_sec": infer_time,
            "n_support_vectors": total_sv,
        }

        comparison_rows.append(
            {
                "model": model_name,
                "kernel": params["kernel"],
                "C": params["C"],
                "gamma": params["gamma"],
                "class_weight": str(params["class_weight"]),
                "accuracy": round(acc, 4),
                "precision_macro": round(float(prec_macro), 4),
                "recall_macro": round(float(rec_macro), 4),
                "f1_macro": round(float(f1_macro), 4),
                "precision_weighted": round(float(prec_weighted), 4),
                "recall_weighted": round(float(rec_weighted), 4),
                "f1_weighted": round(float(f1_weighted), 4),
                "n_support_vectors": total_sv,
                "train_time_sec": round(train_time, 2),
                "infer_time_sec": round(infer_time, 2),
            }
        )

        print(
            f"[DONE] {model_name} | Accuracy={acc:.4f} | "
            f"Macro-F1={f1_macro:.4f} | Weighted-F1={f1_weighted:.4f} | "
            f"Train={train_time:.2f}s | Infer={infer_time:.2f}s | SV={total_sv:,}"
        )
        print(cls_report)

    comparison_df = pd.DataFrame(comparison_rows)
    return results_map, comparison_df


def save_evaluation_reports(
    results_map: Dict[str, Dict[str, Any]],
    comparison_df: pd.DataFrame,
    metadata: Dict[str, Any],
    metrics_txt_path: Path = RESULTS_DIR / "evaluation_metrics.txt",
    comparison_csv_path: Path = RESULTS_DIR / "model_comparison.csv",
) -> Tuple[Path, Path]:
    """Menyimpan laporan metrik lengkap (TXT) dan tabel perbandingan model (CSV)."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    comparison_df.to_csv(comparison_csv_path, index=False, encoding="utf-8")

    best_acc_row = comparison_df.loc[comparison_df["accuracy"].idxmax()]
    best_f1_row = comparison_df.loc[comparison_df["f1_macro"].idxmax()]

    lines = [
        "=" * 78,
        "LAPORAN EVALUASI MODEL SUPPORT VECTOR MACHINE (SVM) - NON-ANN",
        "Proyek: Analisis Sentimen Ulasan Pengguna GTA VI (PKA)",
        "=" * 78,
        "",
        "1. RINGKASAN DATASET & KONFIGURASI PIPELINE",
        "-" * 78,
        f"  Dataset Mentah          : {metadata['raw_path']}",
        f"  Kolom Teks (Auto)       : {metadata['text_col']}",
        f"  Kolom Skor (Auto)       : {metadata['score_col']}",
        f"  Skala Rating Terdeteksi : {metadata['scale_desc']}",
        f"  Aturan Pelabelan        : {metadata['rule_desc']}",
        f"  Jumlah Data Awal        : {metadata['initial_rows']:,}",
        f"  Jumlah Data Pasca-EDA   : {metadata['after_eda_rows']:,}",
        f"  Filter Bahasa (en)      : {metadata['english_rows']:,} "
        f"(dihapus {metadata['non_english_dropped']:,} ulasan non-Inggris dari "
        f"{metadata['unique_languages_detected']} bahasa terdeteksi)",
        f"  Jumlah Data Bersih      : {metadata['final_clean_rows']:,}",
        f"  Rasio Ketidakseimbangan : {metadata['imbalance_ratio']:.2f}x "
        f"(class_weight={metadata['class_weight']})",
        f"  Pembagian Data          : Train={metadata['n_train']:,} (80%) | "
        f"Test={metadata['n_test']:,} (20%) | stratify=y, random_state={RANDOM_STATE}",
        f"  Ekstraksi Fitur TF-IDF  : max_features={TFIDF_MAX_FEATURES}, "
        f"ngram_range={TFIDF_NGRAM_RANGE}, vocab_size={metadata['vocab_size']:,}",
        "",
        "  Distribusi Kelas (Dataset Bersih):",
    ]
    total_clean = metadata["final_clean_rows"]
    for cls_name, cnt in metadata["final_class_counts"].items():
        pct = (cnt / total_clean) * 100.0
        lines.append(f"    - {cls_name:<8}: {cnt:>6,} ({pct:5.2f}%)")

    lines.extend(
        [
            "",
            "2. TABEL PERBANDINGAN MODEL SVM",
            "-" * 78,
            comparison_df.to_string(index=False),
            "",
            f"  Model Accuracy Tertinggi : {best_acc_row['model']} ({best_acc_row['accuracy'] * 100:.2f}%)",
            f"  Model Macro-F1 Tertinggi : {best_f1_row['model']} ({best_f1_row['f1_macro'] * 100:.2f}%)",
            "",
            "3. CLASSIFICATION REPORT & CONFUSION MATRIX DETAIL",
            "=" * 78,
        ]
    )

    class_labels = metadata["class_labels"]
    for model_name, res in results_map.items():
        cm_df = pd.DataFrame(
            res["confusion_matrix"],
            index=[f"Actual_{c}" for c in class_labels],
            columns=[f"Pred_{c}" for c in class_labels],
        )
        lines.extend(
            [
                "",
                f">>> {model_name}",
                f"    Hyperparameters   : {res['params']}",
                f"    Accuracy          : {res['accuracy']:.4f} ({res['accuracy'] * 100:.2f}%)",
                f"    Precision (Macro) : {res['precision_macro']:.4f}",
                f"    Recall (Macro)    : {res['recall_macro']:.4f}",
                f"    F1-Score (Macro)  : {res['f1_macro']:.4f}",
                f"    F1-Score (Weight) : {res['f1_weighted']:.4f}",
                f"    Support Vectors   : {res['n_support_vectors']:,}",
                f"    Waktu Latih       : {res['train_time_sec']:.2f} detik",
                f"    Waktu Prediksi    : {res['infer_time_sec']:.2f} detik",
                "",
                "    Classification Report:",
                res["classification_report"],
                "    Confusion Matrix:",
                cm_df.to_string(),
                "-" * 78,
            ]
        )

    metrics_txt_path.write_text("\n".join(lines), encoding="utf-8")
    return metrics_txt_path, comparison_csv_path


def run_full_pipeline() -> Dict[str, Any]:
    """Menjalankan seluruh tahapan Tugas 2 dari EDA hingga evaluasi & visualisasi."""
    pipeline_start = time.perf_counter()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # TAHAP 1: Exploratory Data Analysis (EDA) & Filter Bahasa Inggris
    # ------------------------------------------------------------------
    raw_df = load_raw_data(RAW_DATA_PATH)
    text_col, score_col = inspect_and_detect_columns(raw_df, verbose=True)
    eda_df, eda_stats = handle_missing_and_duplicates(raw_df, text_col, score_col, verbose=True)
    en_df, lang_stats = filter_english_reviews(eda_df, text_col=text_col, target_lang="en", verbose=True)

    rating_plot_path = plot_rating_distribution(en_df, score_col)
    print(f"[SAVED] Grafik distribusi rating awal  -> {rating_plot_path}")

    # ------------------------------------------------------------------
    # TAHAP 2: Pelabelan Sentimen (Sentiment Labeling)
    # ------------------------------------------------------------------
    labeled_df, label_info = label_sentiment_from_score(en_df, score_col, verbose=True)
    sentiment_plot_path = plot_sentiment_distribution(
        labeled_df, sentiment_col="sentiment", rule_desc=str(label_info["rule_desc"])
    )
    print(f"[SAVED] Grafik distribusi sentimen     -> {sentiment_plot_path}")

    # ------------------------------------------------------------------
    # TAHAP 3: Text Preprocessing
    # ------------------------------------------------------------------
    cleaned_df = preprocess_dataframe(
        labeled_df, text_column=text_col, output_column="cleaned_text", drop_empty=True, verbose=True
    )
    cleaned_csv_path = save_cleaned_data(cleaned_df, CLEANED_DATA_PATH)
    samples_csv_path = save_preprocessing_samples(
        cleaned_df,
        text_col=text_col,
        score_col=score_col,
        sentiment_col="sentiment",
        cleaned_col="cleaned_text",
        filepath=SAMPLES_OUTPUT_PATH,
        n_samples=5,
        random_state=RANDOM_STATE,
    )
    print(f"[SAVED] Dataset bersih                 -> {cleaned_csv_path}")
    print(f"[SAVED] 5 sampel preprocessing         -> {samples_csv_path}")

    # Hitung ulang distribusi & rasio ketidakseimbangan pada data bersih final
    class_labels = [c for c in SENTIMENT_ORDER if c in cleaned_df["sentiment"].unique()]
    final_counts = cleaned_df["sentiment"].value_counts().reindex(class_labels)
    imbalance_ratio = float(final_counts.max() / final_counts.min()) if len(final_counts) > 1 else 1.0
    class_weight = "balanced" if imbalance_ratio >= 1.5 else None

    print("\n[DATASET BERSIH FINAL] Distribusi Kelas:")
    for cls_name, cnt in final_counts.items():
        print(f"  - {cls_name:<8}: {cnt:>6,} ({cnt / len(cleaned_df) * 100:5.2f}%)")
    print(f"  - Rasio maks/min: {imbalance_ratio:.2f}x -> class_weight={class_weight}")

    # ------------------------------------------------------------------
    # TAHAP 4 & 5: Train-Test Split (80/20 Stratified) & Ekstraksi TF-IDF
    # ------------------------------------------------------------------
    X_text = cleaned_df["cleaned_text"]
    y = cleaned_df["sentiment"]

    X_train_text, X_test_text, y_train, y_test = train_test_split(
        X_text,
        y,
        test_size=TEST_SIZE,
        stratify=y,
        random_state=RANDOM_STATE,
    )
    print(
        f"\n[SPLIT] Data Latih: {len(X_train_text):,} (80%) | "
        f"Data Uji: {len(X_test_text):,} (20%) | stratify=y, random_state={RANDOM_STATE}"
    )

    vectorizer = TfidfVectorizer(
        max_features=TFIDF_MAX_FEATURES,
        ngram_range=TFIDF_NGRAM_RANGE,
    )
    X_train_tfidf = vectorizer.fit_transform(X_train_text)
    X_test_tfidf = vectorizer.transform(X_test_text)
    vocab_size = len(vectorizer.vocabulary_)
    print(
        f"[TF-IDF] Matriks Train: {X_train_tfidf.shape} | "
        f"Matriks Test: {X_test_tfidf.shape} | Vocab: {vocab_size:,}"
    )

    # ------------------------------------------------------------------
    # TAHAP 6: Pemodelan SVM Non-ANN (Linear vs RBF)
    # ------------------------------------------------------------------
    results_map, comparison_df = train_and_evaluate_svm(
        X_train_tfidf=X_train_tfidf,
        X_test_tfidf=X_test_tfidf,
        y_train=y_train,
        y_test=y_test,
        class_labels=class_labels,
        class_weight=class_weight,
    )

    # ------------------------------------------------------------------
    # TAHAP 7: Evaluasi & Visualisasi untuk Laporan (300 DPI)
    # ------------------------------------------------------------------
    metadata = {
        "raw_path": str(RAW_DATA_PATH),
        "text_col": text_col,
        "score_col": score_col,
        "scale_desc": label_info["scale_desc"],
        "rule_desc": label_info["rule_desc"],
        "initial_rows": eda_stats["initial_rows"],
        "after_eda_rows": eda_stats["after_eda_rows"],
        "english_rows": lang_stats["english_rows"],
        "non_english_dropped": lang_stats["non_english_dropped"],
        "unique_languages_detected": lang_stats["unique_languages_detected"],
        "final_clean_rows": len(cleaned_df),
        "final_class_counts": {k: int(v) for k, v in final_counts.items()},
        "imbalance_ratio": imbalance_ratio,
        "class_weight": class_weight,
        "class_labels": class_labels,
        "n_train": len(X_train_text),
        "n_test": len(X_test_text),
        "vocab_size": vocab_size,
    }

    metrics_txt_path, comparison_csv_path = save_evaluation_reports(
        results_map=results_map,
        comparison_df=comparison_df,
        metadata=metadata,
    )
    cm_plot_path = plot_confusion_matrices(results_map, class_labels)
    wc_paths = generate_wordclouds(cleaned_df, text_col="cleaned_text", sentiment_col="sentiment")

    total_elapsed = time.perf_counter() - pipeline_start

    print("\n" + "=" * 72)
    print(f"PIPELINE SELESAI TANPA ERROR dalam {total_elapsed:.2f} detik")
    print("=" * 72)
    print(f"  1. Dataset Bersih        : {cleaned_csv_path}")
    print(f"  2. Rating Distribution   : {rating_plot_path}")
    print(f"  3. Sentiment Distribution: {sentiment_plot_path}")
    print(f"  4. Preprocessing Samples : {samples_csv_path}")
    print(f"  5. Evaluation Metrics    : {metrics_txt_path}")
    print(f"  6. Model Comparison CSV  : {comparison_csv_path}")
    print(f"  7. Confusion Matrix PNG  : {cm_plot_path}")
    for cls_name, wc_path in wc_paths.items():
        print(f"  8. WordCloud ({cls_name:<7})  : {wc_path}")
    print("=" * 72)

    return {
        "comparison_df": comparison_df,
        "results_map": results_map,
        "metadata": metadata,
    }


def main() -> None:
    """Titik masuk utama saat menjalankan ``src/train_svm.py``."""
    run_full_pipeline()


if __name__ == "__main__":
    main()
