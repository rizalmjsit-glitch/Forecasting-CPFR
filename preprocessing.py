from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd


REQUIRED_COLUMNS = {
    "tanggal",
    "id_barang",
    "nama_barang",
    "jumlah_permintaan",
}
OPTIONAL_COLUMNS = {"kategori", "satuan", "stok"}


class DataFormatError(ValueError):
    pass


def validate_columns(df: pd.DataFrame) -> None:
    missing = sorted(REQUIRED_COLUMNS.difference(df.columns))
    if missing:
        raise DataFormatError(
            "Kolom wajib tidak ditemukan: " + ", ".join(missing)
        )


def read_input_file(file_path: str | Path) -> pd.DataFrame:
    path = Path(file_path)
    try:
        if path.suffix.lower() == ".csv":
            return pd.read_csv(path)
        if path.suffix.lower() in {".xlsx", ".xls"}:
            return pd.read_excel(path)
    except Exception as exc:
        raise DataFormatError(f"File tidak dapat dibaca: {exc}") from exc
    raise DataFormatError("Format file harus CSV atau Excel (.xlsx/.xls).")


def load_and_validate(file_path: str | Path) -> pd.DataFrame:
    df = read_input_file(file_path)
    validate_columns(df)
    return df


def preprocess_data(
    df: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, int]]:
    validate_columns(df)
    data = df.copy()

    try:
        data["tanggal"] = pd.to_datetime(data["tanggal"], errors="coerce")
    except Exception as exc:
        raise DataFormatError(f"Kolom tanggal tidak valid: {exc}") from exc

    data["jumlah_permintaan"] = pd.to_numeric(
        data["jumlah_permintaan"], errors="coerce"
    )
    if "stok" in data.columns:
        data["stok"] = pd.to_numeric(data["stok"], errors="coerce")

    invalid_tanggal = int(data["tanggal"].isna().sum())
    invalid_id = int(data["id_barang"].isna().sum())
    invalid_nama = int(data["nama_barang"].isna().sum())
    invalid_jumlah = int(data["jumlah_permintaan"].isna().sum())

    data = data.dropna(
        subset=["tanggal", "id_barang", "nama_barang", "jumlah_permintaan"]
    )
    negative_mask = data["jumlah_permintaan"] < 0
    negative_count = int(negative_mask.sum())
    if negative_count:
        raise DataFormatError(
            "Nilai jumlah_permintaan negatif tidak diperbolehkan."
        )

    original_count = len(data)
    data = data.drop_duplicates()
    duplicate_count = original_count - len(data)

    data["minggu"] = data["tanggal"].dt.to_period("W-SUN").dt.start_time

    outlier_mask = pd.Series(False, index=data.index)
    for item_id, group in data.groupby("id_barang", dropna=False):
        values = group["jumlah_permintaan"]
        q1 = values.quantile(0.25)
        q3 = values.quantile(0.75)
        iqr = q3 - q1
        if iqr == 0:
            continue
        low = q1 - 1.5 * iqr
        high = q3 + 1.5 * iqr
        outlier_mask.loc[group.index] = (values < low) | (values > high)
    data["outlier"] = outlier_mask

    if "stok" in data.columns:
        data["stok_nol"] = data["stok"].eq(0)
    else:
        data["stok_nol"] = False

    grouped = (
        data.groupby(["id_barang", "nama_barang", "minggu"], as_index=False)
        .agg(
            jumlah_permintaan=("jumlah_permintaan", "sum"),
            kategori=("kategori", "first") if "kategori" in data else ("nama_barang", "first"),
            satuan=("satuan", "first") if "satuan" in data else ("nama_barang", "first"),
            stok=("stok", "min") if "stok" in data else ("jumlah_permintaan", "sum"),
            outlier=("outlier", "any"),
            stok_nol=("stok_nol", "any"),
        )
    )

    # Remove an unfinished final week: latest week must include a Sunday.
    if not grouped.empty:
        latest_minggu = grouped["minggu"].max()
        latest_data_date = data["tanggal"].max()
        if latest_data_date < latest_minggu + pd.Timedelta(days=6):
            grouped = grouped[grouped["minggu"] < latest_minggu]

    complete_weeks = len(grouped)
    summary = {
        "baris_asli": int(original_count + duplicate_count),
        "baris_setelah_pembersihan": int(len(data)),
        "baris_duplikat_dihapus": duplicate_count,
        "baris_tanggal_tidak_valid": invalid_tanggal,
        "baris_jumlah_tidak_valid": invalid_jumlah,
        "baris_negatif_ditolak": 0,
        "outlier": int(data["outlier"].sum()),
        "minggu_terisi": complete_weeks,
    }
    return data, grouped, summary


# Concise aliases for callers that prefer English names.
validate_input = validate_columns
preprocess = preprocess_data
