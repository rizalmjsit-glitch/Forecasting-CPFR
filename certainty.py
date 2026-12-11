from typing import Iterable, Mapping, Optional


def combine_cf(values: Iterable[float]) -> float:
    cf_values = [float(value) for value in values]
    if not cf_values:
        raise ValueError("Tidak ada evidence yang dapat dihitung.")

    combined = cf_values[0]
    for b in cf_values[1:]:
        a = combined
        if a >= 0 and b >= 0:
            combined = a + b * (1 - a)
        elif a < 0 and b < 0:
            combined = a + b * (1 + a)
        else:
            denominator = 1 - min(abs(a), abs(b))
            if abs(denominator) < 1e-12:
                combined = 0.0
            else:
                combined = (a + b) / denominator
    return float(combined)


def cf_category(cf: Optional[float], config: Mapping | None = None) -> str:
    if cf is None:
        return "CF belum dapat dihitung"

    if config is None:
        high = 0.80
        medium = 0.50
    else:
        category_config = config.get("certainty_categories", {})
        high = float(category_config.get("tinggi_min", 0.80))
        medium = float(category_config.get("sedang_min", 0.50))

    if cf >= high:
        return "Tinggi"
    if cf >= medium:
        return "Sedang"
    return "Rendah"


def calculate_certainty(evidence: Iterable[Mapping]) -> Optional[float]:
    calculable = [
        float(item["cf"])
        for item in evidence
        if item.get("dapat_dihitung", True) and item.get("cf") is not None
    ]
    if not calculable:
        return None
    return combine_cf(calculable)


combine_certainty_factors = combine_cf
