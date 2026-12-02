"""Modul text cleaning dan preprocessing untuk Analisis Sentimen Ulasan GTA VI.

Modul ini bertanggung jawab untuk:
1. Memuat dataset mentah dari ``data/reviews.csv``.
2. Membersihkan dan menormalisasi teks ulasan pengguna (``review_text``).
3. Menyiapkan label sentimen dan menghapus data kosong/duplikat sesuai spesifikasi eksperimen.
4. Menyimpan dataset hasil pembersihan ke ``data/cleaned_reviews.csv``.

Catatan:
    Implementasi lengkap aturan pelabelan, stopword removal, lemmatization/stemming,
    dan filtering bahasa akan dilengkapi pada tahap preprocessing berikutnya.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Optional

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DATA_PATH = PROJECT_ROOT / "data" / "reviews.csv"
CLEANED_DATA_PATH = PROJECT_ROOT / "data" / "cleaned_reviews.csv"


def load_raw_data(filepath: Path = RAW_DATA_PATH) -> pd.DataFrame:
    """Memuat dataset ulasan mentah dari file CSV.

    Args:
        filepath: Lokasi file CSV mentah. Default ke ``data/reviews.csv``.

    Returns:
        DataFrame pandas yang berisi data ulasan mentah.
    """
    if not filepath.exists():
        raise FileNotFoundError(f"Dataset mentah tidak ditemukan di: {filepath}")
    return pd.read_csv(filepath)


def clean_text(text: Optional[str]) -> str:
    """Melakukan pembersihan teks dasar pada satu string ulasan.

    Args:
        text: Teks ulasan mentah.

    Returns:
        Teks ulasan yang telah dibersihkan (case folding, hapus URL/HTML, dan normalisasi spasi).
    """
    if not isinstance(text, str):
        return ""

    cleaned = text.lower()
    cleaned = re.sub(r"https?://\S+|www\.\S+", " ", cleaned)
    cleaned = re.sub(r"<.*?>", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def preprocess_dataframe(
    df: pd.DataFrame,
    text_column: str = "review_text",
) -> pd.DataFrame:
    """Kerangka pipeline preprocessing pada seluruh DataFrame ulasan.

    Args:
        df: DataFrame dataset mentah.
        text_column: Nama kolom yang berisi teks ulasan.

    Returns:
        DataFrame yang telah diproses dan siap disimpan ke ``data/cleaned_reviews.csv``.
    """
    processed = df.copy()
    processed["cleaned_text"] = processed[text_column].apply(clean_text)
    return processed


def save_cleaned_data(
    df: pd.DataFrame,
    filepath: Path = CLEANED_DATA_PATH,
) -> Path:
    """Menyimpan DataFrame hasil preprocessing ke file CSV.

    Args:
        df: DataFrame hasil preprocessing.
        filepath: Lokasi tujuan penyimpanan. Default ke ``data/cleaned_reviews.csv``.

    Returns:
        Path file CSV yang berhasil disimpan.
    """
    filepath.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(filepath, index=False)
    return filepath


def main() -> None:
    """Titik masuk utama saat menjalankan skrip preprocessing secara langsung."""
    print(f"Memuat dataset mentah dari: {RAW_DATA_PATH}")
    raw_df = load_raw_data(RAW_DATA_PATH)
    print(f"Jumlah baris mentah: {len(raw_df):,}")

    cleaned_df = preprocess_dataframe(raw_df)
    output_path = save_cleaned_data(cleaned_df, CLEANED_DATA_PATH)
    print(f"Dataset bersih berhasil disimpan ke: {output_path}")


if __name__ == "__main__":
    main()
