"""Modul text cleaning, pelabelan sentimen, dan preprocessing untuk Ulasan GTA VI.

Modul ini menyediakan:
1. Deteksi otomatis kolom teks ulasan dan kolom skor/rating agar terhindar dari KeyError.
2. Penanganan missing values dan duplikasi data.
3. Konversi otomatis skor/rating ke label sentimen kategorikal berdasarkan skala rating.
4. Pipeline pembersihan teks menyeluruh:
   - Case folding (lowercase)
   - Penghapusan URL, email, tag HTML, tanda baca, angka, dan karakter khusus
   - Tokenization (NLTK RegexpTokenizer)
   - Stopwords removal (NLTK & Scikit-Learn bahasa Inggris)
   - Lemmatization (NLTK WordNetLemmatizer)
5. Penyimpanan dataset bersih ke ``data/cleaned_reviews.csv`` dan 5 sampel perbandingan
   sebelum-sesudah preprocessing ke ``results/preprocessing_samples.csv``.
"""

from __future__ import annotations

import os
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, Optional, Set, Tuple

import nltk
import pandas as pd
from langdetect import DetectorFactory, LangDetectException, detect
from nltk.corpus import stopwords as nltk_stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import RegexpTokenizer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

DetectorFactory.seed = 42

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

RAW_DATA_PATH = PROJECT_ROOT / "data" / "reviews.csv"
CLEANED_DATA_PATH = PROJECT_ROOT / "data" / "cleaned_reviews.csv"
RESULTS_DIR = PROJECT_ROOT / "results"
SAMPLES_OUTPUT_PATH = RESULTS_DIR / "preprocessing_samples.csv"

TEXT_COLUMN_KEYWORDS = (
    "review_text",
    "review",
    "comment",
    "content",
    "ulasan",
    "text",
    "body",
    "feedback",
    "message",
    "opinion",
)
SCORE_COLUMN_KEYWORDS = (
    "score",
    "rating",
    "stars",
    "star",
    "nilai",
    "rate",
    "grade",
    "mark",
    "points",
)

_TOKENIZER = RegexpTokenizer(r"[a-z]+")
_URL_PATTERN = re.compile(r"https?://\S+|www\.\S+", flags=re.IGNORECASE)
_HTML_PATTERN = re.compile(r"<.*?>")
_EMAIL_PATTERN = re.compile(r"\S+@\S+")
_NON_ALPHA_PATTERN = re.compile(r"[^a-z\s]")
_WHITESPACE_PATTERN = re.compile(r"\s+")


def ensure_nltk_resources() -> Dict[str, bool]:
    """Memastikan resource NLTK yang dibutuhkan tersedia secara lokal.

    Returns:
        Dictionary status ketersediaan masing-masing paket NLTK.
    """
    required_resources = {
        "stopwords": "corpora/stopwords",
        "wordnet": "corpora/wordnet",
        "omw-1.4": "corpora/omw-1.4",
    }
    availability: Dict[str, bool] = {}

    for package_name, resource_path in required_resources.items():
        found = False
        for candidate in (resource_path, f"{resource_path}.zip"):
            try:
                nltk.data.find(candidate)
                found = True
                break
            except LookupError:
                continue

        if found:
            availability[package_name] = True
        else:
            try:
                downloaded = nltk.download(package_name, quiet=True)
                availability[package_name] = bool(downloaded)
            except Exception:
                availability[package_name] = False

    return availability


def get_english_stopwords() -> Set[str]:
    """Mengambil gabungan daftar stopwords bahasa Inggris dari NLTK dan Scikit-Learn."""
    combined: Set[str] = set(ENGLISH_STOP_WORDS)
    try:
        combined.update(nltk_stopwords.words("english"))
    except LookupError:
        ensure_nltk_resources()
        try:
            combined.update(nltk_stopwords.words("english"))
        except LookupError:
            print(
                "[WARN] Korpus NLTK stopwords tidak ditemukan; "
                "menggunakan Scikit-Learn ENGLISH_STOP_WORDS."
            )
    return combined


def load_raw_data(filepath: Path = RAW_DATA_PATH) -> pd.DataFrame:
    """Memuat dataset ulasan mentah dari file CSV."""
    if not filepath.exists():
        raise FileNotFoundError(f"Dataset mentah tidak ditemukan di: {filepath}")
    return pd.read_csv(filepath)


def _print_column_summary(df: pd.DataFrame) -> None:
    """Mencetak ringkasan dimensi, tipe data, missing values, dan contoh isi tiap kolom."""
    print("=" * 72)
    print("INFORMASI KOLOM DATASET MENTAH")
    print("=" * 72)
    print(f"Dimensi Awal : {df.shape[0]:,} baris x {df.shape[1]} kolom")
    print(f"Daftar Kolom : {list(df.columns)}")
    print("-" * 72)

    for col in df.columns:
        dtype = str(df[col].dtype)
        null_cnt = int(df[col].isna().sum())
        nunique = int(df[col].nunique(dropna=True))

        non_null = df[col].dropna()
        sample_val = non_null.iloc[0] if not non_null.empty else "N/A"
        sample_str = str(sample_val).replace("\n", " ").replace("\r", " ")
        if len(sample_str) > 65:
            sample_str = sample_str[:62] + "..."

        print(
            f"  - {col:<18} | dtype={dtype:<10} | null={null_cnt:<5} "
            f"| unique={nunique:<6} | sample='{sample_str}'"
        )


def _detect_text_column(df: pd.DataFrame) -> Optional[str]:
    """Mencari kolom yang berisi teks ulasan berdasarkan kata kunci umum."""
    text_candidates = []
    for col in df.columns:
        if pd.api.types.is_string_dtype(df[col]) or df[col].dtype == "object":
            text_candidates.append(col)

    for keyword in TEXT_COLUMN_KEYWORDS:
        for col in text_candidates:
            if keyword in col.lower():
                return col

    # Jika tidak cocok kata kunci, pilih kolom teks dengan rata-rata karakter terpanjang
    longest_col = None
    longest_avg = -1.0
    for col in text_candidates:
        if "id" in col.lower() or "date" in col.lower():
            continue
        avg_len = float(df[col].dropna().astype(str).str.len().mean())
        if avg_len > longest_avg:
            longest_avg = avg_len
            longest_col = col

    if longest_col is not None:
        return longest_col
    return text_candidates[0] if text_candidates else None


def _detect_score_column(df: pd.DataFrame, text_col: str) -> Optional[str]:
    """Mencari kolom numerik yang berisi skor/rating ulasan."""
    for keyword in SCORE_COLUMN_KEYWORDS:
        for col in df.columns:
            if col == text_col:
                continue
            if keyword in col.lower():
                as_number = pd.to_numeric(df[col], errors="coerce")
                if as_number.notna().mean() > 0.5:
                    return col

    # Fallback: pilih kolom numerik dengan jumlah nilai unik paling sedikit (ciri kolom rating)
    best_col = None
    fewest_unique = None
    for col in df.columns:
        if col == text_col or not pd.api.types.is_numeric_dtype(df[col]):
            continue
        nunique = int(df[col].nunique(dropna=True))
        if fewest_unique is None or nunique < fewest_unique:
            fewest_unique = nunique
            best_col = col
    return best_col


def inspect_and_detect_columns(df: pd.DataFrame, verbose: bool = True) -> Tuple[str, str]:
    """Menampilkan info kolom dan mendeteksi otomatis kolom teks serta kolom skor/rating."""
    if verbose:
        _print_column_summary(df)

    text_col = _detect_text_column(df)
    if text_col is None:
        raise ValueError(f"Kolom teks ulasan tidak ditemukan. Kolom tersedia: {list(df.columns)}")

    score_col = _detect_score_column(df, text_col)
    if score_col is None:
        raise ValueError(f"Kolom skor/rating tidak ditemukan. Kolom tersedia: {list(df.columns)}")

    if verbose:
        print("-" * 72)
        print(f"[AUTO-DETECT] Kolom Teks Ulasan : '{text_col}'")
        print(f"[AUTO-DETECT] Kolom Skor/Rating : '{score_col}'")
        print("=" * 72)

    return text_col, score_col


def handle_missing_and_duplicates(
    df: pd.DataFrame,
    text_col: str,
    score_col: str,
    verbose: bool = True,
) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """Menangani missing values, teks kosong, dan baris/ulasan duplikat."""
    cleaned = df.copy()
    initial_rows = len(cleaned)

    # Konversi skor ke numerik untuk memastikan tidak ada nilai korup
    cleaned[score_col] = pd.to_numeric(cleaned[score_col], errors="coerce")

    # Hapus baris dengan missing value pada kolom teks atau skor
    before_null = len(cleaned)
    cleaned = cleaned.dropna(subset=[text_col, score_col])
    null_dropped = before_null - len(cleaned)

    # Hapus baris dengan teks ulasan kosong/hanya spasi
    cleaned[text_col] = cleaned[text_col].astype(str)
    before_blank = len(cleaned)
    cleaned = cleaned[cleaned[text_col].str.strip() != ""]
    blank_dropped = before_blank - len(cleaned)

    # Hapus duplikat identik seluruh kolom
    before_exact_dup = len(cleaned)
    cleaned = cleaned.drop_duplicates()
    exact_dup_dropped = before_exact_dup - len(cleaned)

    # Hapus duplikat teks ulasan (mencegah spam lintas platform & data leakage train-test)
    before_text_dup = len(cleaned)
    cleaned = cleaned.drop_duplicates(subset=[text_col], keep="first")
    text_dup_dropped = before_text_dup - len(cleaned)

    cleaned = cleaned.reset_index(drop=True)

    stats = {
        "initial_rows": initial_rows,
        "null_dropped": null_dropped,
        "blank_dropped": blank_dropped,
        "exact_dup_dropped": exact_dup_dropped,
        "text_dup_dropped": text_dup_dropped,
        "after_eda_rows": len(cleaned),
    }

    if verbose:
        print("\n[EDA] PENANGANAN MISSING VALUES & DUPLIKAT")
        print(f"  - Jumlah baris awal               : {initial_rows:,}")
        print(f"  - Dihapus (missing value teks/skor): {null_dropped:,}")
        print(f"  - Dihapus (teks kosong/whitespace) : {blank_dropped:,}")
        print(f"  - Dihapus (duplikat penuh)         : {exact_dup_dropped:,}")
        print(f"  - Dihapus (duplikat teks ulasan)   : {text_dup_dropped:,}")
        print(f"  - Jumlah baris valid pasca-EDA     : {len(cleaned):,}")

    return cleaned, stats


def _init_langdetect_worker() -> None:
    """Inisialisasi seed deterministik langdetect pada setiap proses worker."""
    DetectorFactory.seed = 42


def _detect_lang_single(text: Any) -> str:
    """Mendeteksi kode bahasa ISO-639-1 dari satu teks ulasan."""
    if not isinstance(text, str):
        return "unknown"
    snippet = _URL_PATTERN.sub(" ", text)
    snippet = _HTML_PATTERN.sub(" ", snippet)
    snippet = _WHITESPACE_PATTERN.sub(" ", snippet).strip()[:500]
    if not snippet or not any(ch.isalpha() for ch in snippet):
        return "unknown"
    try:
        return detect(snippet)
    except LangDetectException:
        return "unknown"


def filter_english_reviews(
    df: pd.DataFrame,
    text_col: str,
    target_lang: str = "en",
    lang_col: str = "detected_lang",
    verbose: bool = True,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Mendeteksi bahasa ulasan dengan ``langdetect`` dan memfilter hanya bahasa target (Inggris).

    Args:
        df: DataFrame pasca-EDA (setelah penanganan missing values & duplikat).
        text_col: Nama kolom teks ulasan mentah.
        target_lang: Kode bahasa ISO target. Default ``'en'`` (bahasa Inggris).
        lang_col: Nama kolom untuk menyimpan hasil deteksi bahasa.
        verbose: Jika True, cetak ringkasan distribusi bahasa terdeteksi.

    Returns:
        Tuple ``(filtered_df, lang_stats)``.
    """
    DetectorFactory.seed = 42
    texts = df[text_col].astype(str).tolist()
    total_before = len(texts)

    if verbose:
        print(
            f"\n[LANGUAGE FILTER] Mendeteksi bahasa pada {total_before:,} ulasan "
            f"(langdetect, target='{target_lang}')..."
        )

    n_workers = min(4, os.cpu_count() or 1)
    detected_langs = None
    if total_before >= 2000 and n_workers > 1:
        try:
            with ProcessPoolExecutor(
                max_workers=n_workers, initializer=_init_langdetect_worker
            ) as executor:
                detected_langs = list(
                    executor.map(_detect_lang_single, texts, chunksize=500)
                )
        except Exception:
            detected_langs = None

    if detected_langs is None:
        detected_langs = [_detect_lang_single(t) for t in texts]

    working = df.copy()
    working[lang_col] = detected_langs

    lang_counts = working[lang_col].value_counts()
    top_languages = {str(k): int(v) for k, v in lang_counts.head(10).items()}

    filtered = working[working[lang_col] == target_lang].reset_index(drop=True)
    kept_rows = len(filtered)
    removed_rows = total_before - kept_rows
    kept_pct = (kept_rows / total_before * 100.0) if total_before > 0 else 0.0

    lang_stats: Dict[str, Any] = {
        "target_lang": target_lang,
        "total_before_lang_filter": total_before,
        "english_rows": kept_rows,
        "non_english_dropped": removed_rows,
        "english_pct": kept_pct,
        "unique_languages_detected": int(working[lang_col].nunique()),
        "top_languages": top_languages,
    }

    if verbose:
        print(f"  - Total bahasa terdeteksi         : {lang_stats['unique_languages_detected']} bahasa")
        print(f"  - Ulasan bahasa Inggris ('{target_lang}')    : {kept_rows:,} ({kept_pct:.2f}%)")
        print(
            f"  - Dihapus (non-Inggris / unknown) : {removed_rows:,} "
            f"({100.0 - kept_pct:.2f}%)"
        )
        print("  - 8 Bahasa teratas terdeteksi     :")
        for code, cnt in list(top_languages.items())[:8]:
            pct = (cnt / total_before * 100.0) if total_before > 0 else 0.0
            print(f"      * {code:<8}: {cnt:>6,} ({pct:5.2f}%)")

    return filtered, lang_stats


def label_sentiment_from_score(
    df: pd.DataFrame,
    score_col: str,
    sentiment_col: str = "sentiment",
    verbose: bool = True,
) -> Tuple[pd.DataFrame, Dict[str, object]]:
    """Mengonversi skor/rating skala 0–10 menjadi label sentimen (Negatif, Netral, Positif)."""
    labeled = df.copy()
    scores = labeled[score_col]
    min_score = float(scores.min())
    max_score = float(scores.max())

    if min_score < 0.0 or max_score > 10.0:
        raise ValueError(
            f"Skor berada di luar rentang 0–10 (terdeteksi {min_score:g}–{max_score:g}). "
            "Sesuaikan aturan pelabelan pada label_sentiment_from_score()."
        )

    scale_desc = f"{min_score:g}–{max_score:g} (skala 0–10)"
    rule_desc = "Skor >= 7: Positif | Skor 5–6: Netral | Skor <= 4: Negatif"

    def _map_score(val: float) -> str:
        if val >= 7:
            return "Positif"
        elif val >= 5:
            return "Netral"
        else:
            return "Negatif"

    labeled[sentiment_col] = scores.apply(_map_score)

    class_order = [c for c in ("Negatif", "Netral", "Positif") if c in labeled[sentiment_col].unique()]
    counts = labeled[sentiment_col].value_counts().reindex(class_order)
    total = len(labeled)
    imbalance_ratio = float(counts.max() / counts.min()) if len(counts) > 1 and counts.min() > 0 else 1.0
    is_imbalanced = imbalance_ratio >= 1.5

    info: Dict[str, object] = {
        "min_score": min_score,
        "max_score": max_score,
        "scale_desc": scale_desc,
        "rule_desc": rule_desc,
        "class_counts": {k: int(v) for k, v in counts.items()},
        "imbalance_ratio": imbalance_ratio,
        "is_imbalanced": is_imbalanced,
    }

    if verbose:
        print("\n[PELABELAN SENTIMEN OTOMATIS]")
        print(f"  - Skala rating terdeteksi : {scale_desc}")
        print(f"  - Aturan pelabelan        : {rule_desc}")
        print("  - Distribusi kelas        :")
        for cls_name, cnt in counts.items():
            pct = (cnt / total) * 100.0
            print(f"      * {cls_name:<8}: {cnt:>6,} ({pct:5.2f}%)")
        status_imb = (
            f"IMBALANCED (rasio maks/min = {imbalance_ratio:.2f}x -> gunakan class_weight='balanced')"
            if is_imbalanced
            else f"SEIMBANG (rasio maks/min = {imbalance_ratio:.2f}x)"
        )
        print(f"  - Status keseimbangan     : {status_imb}")

    return labeled, info


def clean_text(
    text: Optional[str],
    stop_words: Optional[Set[str]] = None,
    lemmatizer: Optional[WordNetLemmatizer] = None,
    lemma_cache: Optional[Dict[str, str]] = None,
) -> str:
    """Membersihkan satu string ulasan secara menyeluruh.

    Tahapan:
        1. Case folding (lowercase)
        2. Penghapusan URL, email, dan tag HTML
        3. Penghapusan tanda baca, angka, dan karakter khusus
        4. Tokenization menggunakan NLTK RegexpTokenizer
        5. Stopwords removal (bahasa Inggris: NLTK + Scikit-Learn)
        6. Lemmatization menggunakan NLTK WordNetLemmatizer
    """
    if not isinstance(text, str) or not text.strip():
        return ""

    if stop_words is None:
        stop_words = get_english_stopwords()
    if lemmatizer is None:
        lemmatizer = WordNetLemmatizer()
    if lemma_cache is None:
        lemma_cache = {}

    # 1. Case folding
    cleaned = text.lower()
    # 2. Hapus URL, tag HTML, dan email
    cleaned = _URL_PATTERN.sub(" ", cleaned)
    cleaned = _HTML_PATTERN.sub(" ", cleaned)
    cleaned = _EMAIL_PATTERN.sub(" ", cleaned)
    # 3. Hapus tanda baca, angka, dan karakter khusus (hanya huruf a-z dan spasi)
    cleaned = _NON_ALPHA_PATTERN.sub(" ", cleaned)
    cleaned = _WHITESPACE_PATTERN.sub(" ", cleaned).strip()

    # 4. Tokenization
    tokens = _TOKENIZER.tokenize(cleaned)

    # 5 & 6. Stopwords removal + Lemmatization (pakai cache agar kata sama tidak diproses ulang)
    processed_tokens = []
    for token in tokens:
        if len(token) <= 1 or token in stop_words:
            continue

        if token not in lemma_cache:
            lemma_cache[token] = lemmatizer.lemmatize(token)
        lemma = lemma_cache[token]

        if len(lemma) > 1 and lemma not in stop_words:
            processed_tokens.append(lemma)

    return " ".join(processed_tokens)


def preprocess_dataframe(
    df: pd.DataFrame,
    text_column: str = "review_text",
    output_column: str = "cleaned_text",
    drop_empty: bool = True,
    verbose: bool = True,
) -> pd.DataFrame:
    """Menjalankan pipeline text preprocessing menyeluruh pada seluruh DataFrame."""
    ensure_nltk_resources()
    stop_words = get_english_stopwords()
    lemmatizer = WordNetLemmatizer()
    lemma_cache: Dict[str, str] = {}

    if verbose:
        print(f"\n[PREPROCESSING] Memproses {len(df):,} teks ulasan...")
        print(f"  - Jumlah stopwords aktif : {len(stop_words):,} kata (NLTK + Scikit-Learn)")
        print("  - Lemmatizer             : NLTK WordNetLemmatizer")

    processed = df.copy()
    processed[output_column] = [
        clean_text(t, stop_words=stop_words, lemmatizer=lemmatizer, lemma_cache=lemma_cache)
        for t in processed[text_column]
    ]

    if drop_empty:
        before_drop = len(processed)
        processed = processed[processed[output_column].str.strip() != ""].reset_index(drop=True)
        empty_after_clean = before_drop - len(processed)
        if verbose:
            print(
                f"  - Dihapus (kosong pasca-cleaning, mis. non-Latin/angka/emoji saja): "
                f"{empty_after_clean:,}"
            )
            print(f"  - Jumlah data bersih siap latih  : {len(processed):,}")

    return processed


def save_preprocessing_samples(
    df: pd.DataFrame,
    text_col: str,
    score_col: str,
    sentiment_col: str = "sentiment",
    cleaned_col: str = "cleaned_text",
    filepath: Path = SAMPLES_OUTPUT_PATH,
    n_samples: int = 5,
    random_state: int = 42,
) -> Path:
    """Menyimpan 5 sampel perbandingan teks sebelum dan sesudah preprocessing ke CSV."""
    filepath.parent.mkdir(parents=True, exist_ok=True)

    # Pilih sampel representatif lintas kelas dengan panjang teks yang informatif (60-350 karakter)
    candidates = df[
        (df[text_col].str.len() >= 60)
        & (df[text_col].str.len() <= 350)
        & (df[cleaned_col].str.split().str.len() >= 6)
    ]
    if len(candidates) < n_samples:
        candidates = df[df[cleaned_col].str.strip() != ""]

    # Ambil sampel representatif per kelas: 2 Positif, 2 Negatif, 1 Netral
    selected_parts = []
    if sentiment_col in candidates.columns:
        quotas = [("Positif", 2), ("Negatif", 2), ("Netral", 1)]
        for cls_name, target_count in quotas:
            subset = candidates[candidates[sentiment_col] == cls_name]
            if not subset.empty:
                take_n = min(target_count, len(subset))
                selected_parts.append(subset.sample(n=take_n, random_state=random_state))

    samples_df = pd.concat(selected_parts) if selected_parts else pd.DataFrame()

    # Jika jumlah sampel masih kurang dari target, lengkapi dari sisa kandidat yang belum terpilih
    if len(samples_df) < n_samples:
        remaining = candidates.drop(index=samples_df.index, errors="ignore")
        extra_n = min(n_samples - len(samples_df), len(remaining))
        if extra_n > 0:
            extra_df = remaining.sample(n=extra_n, random_state=random_state)
            samples_df = pd.concat([samples_df, extra_df])

    samples_df = samples_df.head(n_samples).reset_index(drop=True)

    export_df = pd.DataFrame(
        {
            "sample_no": range(1, len(samples_df) + 1),
            "score": samples_df[score_col].values,
            "sentiment": samples_df[sentiment_col].values if sentiment_col in samples_df.columns else "",
            "original_text": samples_df[text_col].astype(str).str.replace(r"[\r\n]+", " ", regex=True).values,
            "cleaned_text": samples_df[cleaned_col].astype(str).values,
        }
    )
    export_df.to_csv(filepath, index=False, encoding="utf-8-sig")
    return filepath


def save_cleaned_data(
    df: pd.DataFrame,
    filepath: Path = CLEANED_DATA_PATH,
) -> Path:
    """Menyimpan DataFrame hasil preprocessing ke ``data/cleaned_reviews.csv``."""
    filepath.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(filepath, index=False, encoding="utf-8")
    return filepath


def main() -> None:
    """Titik masuk utama saat menjalankan ``src/preprocessing.py`` secara langsung."""
    raw_df = load_raw_data(RAW_DATA_PATH)
    text_col, score_col = inspect_and_detect_columns(raw_df, verbose=True)
    eda_df, _ = handle_missing_and_duplicates(raw_df, text_col, score_col, verbose=True)
    en_df, _ = filter_english_reviews(eda_df, text_col=text_col, target_lang="en", verbose=True)
    labeled_df, _ = label_sentiment_from_score(en_df, score_col, verbose=True)
    cleaned_df = preprocess_dataframe(labeled_df, text_column=text_col, verbose=True)

    cleaned_path = save_cleaned_data(cleaned_df, CLEANED_DATA_PATH)
    samples_path = save_preprocessing_samples(
        cleaned_df, text_col=text_col, score_col=score_col, filepath=SAMPLES_OUTPUT_PATH
    )
    print(f"\n[OK] Dataset bersih disimpan ke  : {cleaned_path}")
    print(f"[OK] 5 sampel preprocessing ke   : {samples_path}")


if __name__ == "__main__":
    main()
