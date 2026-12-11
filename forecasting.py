from typing import Iterable, Optional

import numpy as np
import pandas as pd


def moving_average(values: Iterable[float], window: int = 4) -> float:
    if isinstance(window, bool) or not isinstance(window, (int, np.integer)):
        raise ValueError("window harus berupa bilangan bulat.")
    if window < 1:
        raise ValueError("window harus minimal 1.")
    series = pd.Series(list(values), dtype="float64").dropna()
    if len(series) < window:
        raise ValueError("data belum cukup")
    return float(series.tail(window).mean())


def forecast_next_week(values: Iterable[float], window: int = 4) -> float:
    return moving_average(values, window)


def walk_forward_forecast(
    values: Iterable[float],
    window: int = 4,
) -> pd.DataFrame:
    series = pd.Series(list(values), dtype="float64")
    predictions = []
    for position in range(window, len(series)):
        history = series.iloc[max(0, position - window):position]
        if history.isna().any() or len(history) < window:
            predictions.append(np.nan)
        else:
            predictions.append(float(history.mean()))
    return pd.DataFrame(
        {
            "aktual": series.iloc[window:].reset_index(drop=True),
            "prediksi": predictions,
        }
    )


def mape(
    actual: Iterable[float],
    predicted: Iterable[float],
) -> Optional[float]:
    actual_series = pd.Series(list(actual), dtype="float64")
    predicted_series = pd.Series(list(predicted), dtype="float64")
    if len(actual_series) != len(predicted_series):
        raise ValueError("Panjang aktual dan prediksi harus sama.")
    valid = actual_series.notna() & predicted_series.notna() & actual_series.gt(0)
    if not valid.any():
        return None
    return float(
        (
            (actual_series[valid] - predicted_series[valid]).abs()
            / actual_series[valid].abs()
        ).mean()
        * 100
    )
