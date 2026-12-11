from typing import Iterable, Optional

import numpy as np
import pandas as pd


def _paired_series(
    actual: Iterable[float],
    predicted: Iterable[float],
) -> tuple[pd.Series, pd.Series]:
    actual_series = pd.Series(list(actual), dtype="float64")
    predicted_series = pd.Series(list(predicted), dtype="float64")
    if len(actual_series) != len(predicted_series):
        raise ValueError("Panjang aktual dan prediksi harus sama.")
    return actual_series, predicted_series


def mae(actual: Iterable[float], predicted: Iterable[float]) -> Optional[float]:
    actual_series, predicted_series = _paired_series(actual, predicted)
    valid = actual_series.notna() & predicted_series.notna()
    if not valid.any():
        return None
    return float((actual_series[valid] - predicted_series[valid]).abs().mean())


def mse(actual: Iterable[float], predicted: Iterable[float]) -> Optional[float]:
    actual_series, predicted_series = _paired_series(actual, predicted)
    valid = actual_series.notna() & predicted_series.notna()
    if not valid.any():
        return None
    error = actual_series[valid] - predicted_series[valid]
    return float((error * error).mean())


def stock_indication(actual: float, predicted: float) -> str:
    if pd.isna(actual) or pd.isna(predicted):
        return "tidak dapat dinilai"
    if predicted > actual:
        return "overstock"
    if predicted < actual:
        return "stockout"
    return "sesuai"


def percentage_error(actual: float, predicted: float) -> Optional[float]:
    if pd.isna(actual) or pd.isna(predicted) or actual <= 0:
        return None
    return abs(actual - predicted) / abs(actual) * 100


def average_percentage_error_by_category(
    cf_category: Iterable[str],
    actual: Iterable[float],
    predicted: Iterable[float],
) -> pd.DataFrame:
    category_series = pd.Series(list(cf_category), dtype="object")
    actual_series, predicted_series = _paired_series(actual, predicted)
    if len(category_series) != len(actual_series):
        raise ValueError("Panjang kategori dan data evaluasi harus sama.")

    errors = [
        percentage_error(actual_series.iloc[index], predicted_series.iloc[index])
        for index in range(len(actual_series))
    ]
    frame = pd.DataFrame(
        {
            "kategori_cf": category_series,
            "galat_persen": errors,
        }
    )
    if frame.empty:
        return pd.DataFrame(columns=["kategori_cf", "rata_rata_galat_persen"])

    result = (
        frame.dropna(subset=["galat_persen"])
        .groupby("kategori_cf", as_index=False)["galat_persen"]
        .mean()
        .rename(columns={"galat_persen": "rata_rata_galat_persen"})
    )
    return result


def evaluate_pairs(
    actual: Iterable[float],
    predicted: Iterable[float],
) -> pd.DataFrame:
    actual_series, predicted_series = _paired_series(actual, predicted)
    frame = pd.DataFrame({"aktual": actual_series, "prediksi": predicted_series})
    frame["indikasi"] = [
        stock_indication(actual, prediction)
        for actual, prediction in zip(frame["aktual"], frame["prediksi"])
    ]
    frame["galat_persen"] = [
        percentage_error(actual, prediction)
        for actual, prediction in zip(frame["aktual"], frame["prediksi"])
    ]
    return frame
