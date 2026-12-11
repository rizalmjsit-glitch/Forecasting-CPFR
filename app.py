from pathlib import Path
import json
from typing import Optional

import pandas as pd
import plotly.express as px
import streamlit as st
import yaml
import numpy as np

from certainty import cf_category, combine_cf
from database import (
    get_predictions,
    get_requests,
    initialize_database,
    insert_raw_requests,
    save_prediction,
)
from evaluation import average_percentage_error_by_category, mae, mse, stock_indication
from forecasting import moving_average
from preprocessing import DataFormatError, preprocess_data


BASE_DIR = Path(__file__).resolve().parent
CONFIG_PATH = BASE_DIR / "config.yaml"
DB_PATH = BASE_DIR / "data" / "app.db"
DUMMY_PATH = BASE_DIR / "data" / "contoh_permintaan_kafe.csv"


st.set_page_config(page_title="Forecasting CPFR Kafe", layout="wide")


@st.cache_data
def load_config() -> dict:
    with CONFIG_PATH.open("r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def save_config(config: dict) -> None:
    with CONFIG_PATH.open("w", encoding="utf-8") as file:
        yaml.safe_dump(config, file, sort_keys=False, allow_unicode=True)
    load_config.clear()


def json_safe(value):
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return float(value)
    if value is pd.NA:
        return None
    return value


def build_item_series(weekly: pd.DataFrame) -> pd.DataFrame:
    if weekly.empty:
        return pd.DataFrame()

    first_week = weekly["minggu"].min()
    last_week = weekly["minggu"].max()
    timeline = pd.date_range(first_week, last_week, freq="7D")
    parts = []

    for item_id, group in weekly.groupby("id_barang"):
        base = pd.DataFrame({"minggu": timeline})
        item = group.set_index("minggu")
        base["id_barang"] = item_id
        base["nama_barang"] = item["nama_barang"].iloc[0]
        base["jumlah_permintaan"] = base["minggu"].map(
            item["jumlah_permintaan"]
        )
        if "satuan" in item.columns:
            base["satuan"] = item["satuan"].iloc[0]
        else:
            base["satuan"] = None
        if "kategori" in item.columns:
            base["kategori"] = item["kategori"].iloc[0]
        else:
            base["kategori"] = None
        parts.append(base)

    return pd.concat(parts, ignore_index=True)


def walk_forward_with_cf(
    item_series: pd.Series,
    forecast_window: int,
    config: dict,
) -> pd.DataFrame:
    values = pd.Series(item_series, dtype="float64").reset_index(drop=True)
    predictions = []
    cf_values = []
    categories = []

    for position in range(len(values)):
        prior = values.iloc[:position].dropna()
        if len(prior) < forecast_window:
            predictions.append(None)
            cf_values.append(None)
            categories.append("CF belum dapat dihitung")
            continue

        prior_window = prior.tail(forecast_window)
        try:
            prediction = moving_average(prior_window, forecast_window)
        except ValueError:
            prediction = None
        predictions.append(prediction)

        _, _, evidence = calculate_evidence(
            values.iloc[:position],
            forecast_window,
            config,
        )
        cf = combine_evidence(evidence, config)
        cf_values.append(cf)
        categories.append(cf_category(cf, config))

    return pd.DataFrame(
        {
            "aktual": values,
            "prediksi": predictions,
            "cf": cf_values,
            "kategori_cf": categories,
        }
    )


def calculate_evidence(
    values: pd.Series,
    forecast_window: int,
    config: dict,
) -> tuple[list[dict], Optional[float], dict]:
    values = pd.Series(values, dtype="float64").reset_index(drop=True)
    thresholds = config["evidence_thresholds"]
    weights = config["certainty_weights"]
    evidence = {}

    last12 = values.tail(12)
    if len(last12) >= thresholds["completeness_weeks"]:
        filled_ratio = last12.notna().mean()
        met = filled_ratio >= thresholds["completeness"]
        mb_md = (
            weights["E1"] if met else weights
        )
        if met:
            cf = float(mb_md["met_mb"] - mb_md["met_md"])
        else:
            cf = float(weights["not_met_mb"] - weights["not_met_md"])
        evidence["E1"] = {
            "dapat_dihitung": True,
            "terpenuhi": met,
            "nilai": float(filled_ratio),
            "cf": cf,
        }
    else:
        evidence["E1"] = {"dapat_dihitung": False, "terpenuhi": None, "nilai": None, "cf": None}

    filled = values.dropna()
    stability_window = filled.tail(forecast_window)
    if (
        len(stability_window) >= thresholds["stability_min_data"]
        and float(stability_window.mean()) != 0
    ):
        mean = float(stability_window.mean())
        cv = float(stability_window.std(ddof=1) / abs(mean))
        met = cv <= thresholds["coefficient_variation"]
        cf = float(
            (weights["E2"]["met_mb"] - weights["E2"]["met_md"])
            if met
            else (weights["not_met_mb"] - weights["not_met_md"])
        )
        evidence["E2"] = {
            "dapat_dihitung": True,
            "terpenuhi": met,
            "nilai": float(cv),
            "cf": cf,
        }
    else:
        evidence["E2"] = {"dapat_dihitung": False, "terpenuhi": None, "nilai": None, "cf": None}

    pairs = []
    for position in range(len(values)):
        actual = values.iloc[position]
        prior = values.iloc[:position].dropna()
        if pd.isna(actual) or actual <= 0 or len(prior) < forecast_window:
            continue
        try:
            predicted = moving_average(prior.tail(forecast_window), forecast_window)
        except ValueError:
            continue
        pairs.append((actual, predicted))
    eligible_pairs = pairs[-4:]

    if len(eligible_pairs) >= 4:
        percentage_errors = [
            abs(actual - predicted) / abs(actual) * 100
            for actual, predicted in eligible_pairs
        ]
        mape = sum(percentage_errors) / len(percentage_errors)
        met = mape <= thresholds["mape"] * 100
        cf = float(
            (weights["E3"]["met_mb"] - weights["E3"]["met_md"])
            if met
            else (weights["not_met_mb"] - weights["not_met_md"])
        )
        evidence["E3"] = {
            "dapat_dihitung": True,
            "terpenuhi": met,
            "nilai": float(mape),
            "cf": cf,
        }
    else:
        evidence["E3"] = {"dapat_dihitung": False, "terpenuhi": None, "nilai": None, "cf": None}

    calculable = [
        evidence[key]["cf"]
        for key in ("E1", "E2", "E3")
        if evidence[key]["dapat_dihitung"]
    ]
    cf = combine_cf(calculable) if calculable else None
    return list(evidence.values()), cf, evidence


def combine_evidence(evidence: dict, config: dict) -> Optional[float]:
    calculable = [
        evidence[key]["cf"]
        for key in ("E1", "E2", "E3")
        if evidence[key]["dapat_dihitung"]
    ]
    return combine_cf(calculable) if calculable else None


def render_upload_page() -> None:
    st.header("1. Upload dan preprocessing")

    col1, col2 = st.columns([3, 1])
    with col1:
        uploaded = st.file_uploader("Unggah CSV atau Excel", type=["csv", "xlsx", "xls"])
    with col2:
        use_dummy = st.button("Gunakan data contoh dummy")

    source_path = None
    if use_dummy:
        source_path = DUMMY_PATH
    elif uploaded is not None:
        temp_path = BASE_DIR / "data" / uploaded.name
        temp_path.write_bytes(uploaded.getvalue())
        source_path = temp_path

    if source_path is None:
        st.info("Belum ada data diproses.")
        if DUMMY_PATH.exists():
            st.download_button(
                "Unduh data contoh",
                DUMMY_PATH.read_bytes(),
                file_name="contoh_permintaan_kafe.csv",
                mime="text/csv",
            )
        return

    try:
        if source_path.suffix.lower() == ".csv":
            raw = pd.read_csv(source_path)
        else:
            raw = pd.read_excel(source_path)
        cleaned, weekly, summary = preprocess_data(raw)
        insert_raw_requests(cleaned, DB_PATH)

        st.success("Data berhasil diproses.")
        summary_df = pd.DataFrame(
            [{"Ringkasan": key, "Nilai": value} for key, value in summary.items()]
        )
        st.dataframe(summary_df, hide_index=True, use_container_width=True)

        c1, c2 = st.columns(2)
        c1.subheader("Ringkasan mingguan")
        c1.dataframe(weekly, hide_index=True, use_container_width=True)
        c2.subheader("Data dibersihkan")
        c2.dataframe(cleaned, hide_index=True, use_container_width=True)

        st.session_state["weekly"] = weekly
        st.session_state["cleaned"] = cleaned

    except (DataFormatError, ValueError, KeyError) as exc:
        st.error(f"File tidak dapat diproses: {exc}")


def render_results_page() -> None:
    st.header("2. Hasil Forecast")
    config = load_config()

    weekly = st.session_state.get("weekly")
    if weekly is None:
        try:
            if DUMMY_PATH.exists():
                raw = pd.read_csv(DUMMY_PATH)
                _, weekly, _ = preprocess_data(raw)
                st.session_state["weekly"] = weekly
        except (DataFormatError, ValueError, KeyError):
            st.error("Data contoh tidak dapat dimuat.")
            return

    if weekly is None or weekly.empty:
        st.info("Proses data pada halaman Upload terlebih dahulu.")
        return

    item_series = build_item_series(weekly)
    forecast_window = int(config["evidence_thresholds"]["forecast_window"])
    rows = []

    for item_id, group in item_series.groupby("id_barang"):
        group = group.sort_values("minggu")
        filled = group["jumlah_permintaan"].dropna()
        metadata = group.iloc[0]

        if len(filled) < forecast_window:
            prediction = None
            evidence = {
                "E1": {"dapat_dihitung": False, "cf": None},
                "E2": {"dapat_dihitung": False, "cf": None},
                "E3": {"dapat_dihitung": False, "cf": None},
            }
            target_week = group["minggu"].max() + pd.Timedelta(days=7)
        else:
            prediction = moving_average(filled.tail(forecast_window), forecast_window)
            _, cf, evidence = calculate_evidence(
                group["jumlah_permintaan"],
                forecast_window,
                config,
            )
            target_week = group["minggu"].max() + pd.Timedelta(days=7)

        cf = combine_evidence(evidence, config)
        rows.append(
            {
                "id_barang": item_id,
                "nama_barang": metadata["nama_barang"],
                "minggu": target_week,
                "prediksi": prediction,
                "satuan": metadata.get("satuan"),
                "cf": cf,
                "kategori_cf": cf_category(cf, config),
                "rincian_evidence": json.dumps(
                    json_safe(evidence),
                    ensure_ascii=False,
                ),
            }
        )
        save_prediction(
            item_id,
            target_week,
            prediction,
            cf,
            evidence,
            config,
            DB_PATH,
        )

    result = pd.DataFrame(rows)
    st.dataframe(
        result[
            ["id_barang", "nama_barang", "minggu", "prediksi", "satuan", "cf", "kategori_cf", "rincian_evidence"]
        ],
        hide_index=True,
        use_container_width=True,
    )
    st.caption(
        "Catatan: CF menilai keyakinan evidence dan bukan probabilitas prediksi benar "
        "serta tidak mengubah angka prediksi."
    )
    csv = result.to_csv(index=False).encode("utf-8-sig")
    st.download_button(
        "Ekspor hasil CSV",
        csv,
        file_name="hasil_forecasting.csv",
        mime="text/csv",
    )


def render_evaluation_page() -> None:
    st.header("3. Evaluasi")
    config = load_config()
    weekly = st.session_state.get("weekly")

    if weekly is None or weekly.empty:
        st.info("Proses data pada halaman Upload terlebih dahulu.")
        return

    item_series = build_item_series(weekly)
    forecast_window = int(config["evidence_thresholds"]["forecast_window"])
    all_metrics = []
    all_errors = []

    for item_id, group in item_series.groupby("id_barang"):
        group = group.sort_values("minggu")
        result = walk_forward_with_cf(
            group["jumlah_permintaan"],
            forecast_window,
            config,
        )
        result["minggu"] = group["minggu"].values
        result["id_barang"] = item_id
        valid = result.dropna(subset=["aktual", "prediksi"])

        all_metrics.append(
            {
                "id_barang": item_id,
                "nama_barang": group["nama_barang"].iloc[0],
                "MAE": mae(valid["aktual"], valid["prediksi"]),
                "MSE": mse(valid["aktual"], valid["prediksi"]),
            }
        )
        all_errors.append(result)

        chart = result.dropna(subset=["aktual", "prediksi"])
        if not chart.empty:
            fig = px.line(
                chart,
                x="minggu",
                y=["aktual", "prediksi"],
                title=f"Aktual vs Prediksi - {item_id}",
                labels={"value": "Permintaan", "variable": "Keterangan"},
            )
            st.plotly_chart(fig, use_container_width=True)

    st.subheader("MAE dan MSE per barang")
    st.dataframe(pd.DataFrame(all_metrics), hide_index=True, use_container_width=True)

    evaluation = pd.concat(all_errors, ignore_index=True)
    if not evaluation.empty:
        st.subheader("Distribusi kategori CF")
        cf_counts = evaluation["kategori_cf"].value_counts().rename_axis("Kategori CF").reset_index(name="Jumlah")
        st.plotly_chart(
            px.bar(cf_counts, x="Kategori CF", y="Jumlah", title="Distribusi CF"),
            use_container_width=True,
        )

        st.subheader("Rata-rata galat persentase berdasarkan kategori CF")
        comparison = average_percentage_error_by_category(
            evaluation["kategori_cf"],
            evaluation["aktual"],
            evaluation["prediksi"],
        )
        st.dataframe(comparison, hide_index=True, use_container_width=True)

        evaluation["indikasi"] = [
            stock_indication(actual, prediction)
            for actual, prediction in zip(evaluation["aktual"], evaluation["prediksi"])
        ]
        st.subheader("Indikasi prediksi")
        st.dataframe(
            evaluation[
                ["id_barang", "minggu", "aktual", "prediksi", "indikasi", "cf", "kategori_cf"]
            ].dropna(subset=["prediksi"]),
            hide_index=True,
            use_container_width=True,
        )


def render_settings_page() -> None:
    st.header("4. Pengaturan")
    config = load_config()
    weights = config["certainty_weights"]
    thresholds = config["evidence_thresholds"]
    categories = config["certainty_categories"]

    st.subheader("Bobot Certainty Factor")
    mb_values = {}
    md_values = {}
    for evidence in ("E1", "E2", "E3"):
        mb_values[evidence] = st.number_input(
            f"{evidence} MB terpenuhi",
            0.0,
            1.0,
            float(weights[evidence]["met_mb"]),
            0.05,
            key=f"mb_met_{evidence}",
        )
        md_values[evidence] = st.number_input(
            f"{evidence} MD terpenuhi",
            0.0,
            1.0,
            float(weights[evidence]["met_md"]),
            0.05,
            key=f"md_met_{evidence}",
        )

    not_met_mb = st.number_input(
        "MB tidak terpenuhi", 0.0, 1.0, float(weights["not_met_mb"]), 0.05
    )
    not_met_md = st.number_input(
        "MD tidak terpenuhi", 0.0, 1.0, float(weights["not_met_md"]), 0.05
    )

    st.subheader("Ambang evidence")
    completeness = st.number_input(
        "Ambang kelengkapan", 0.0, 1.0, float(thresholds["completeness"]), 0.01
    )
    coefficient_variation = st.number_input(
        "Ambang koefisien variasi", 0.0, 5.0,
        float(thresholds["coefficient_variation"]), 0.01
    )
    mape_threshold = st.number_input(
        "Ambang MAPE", 0.0, 5.0, float(thresholds["mape"]), 0.01
    )
    forecast_window = st.number_input(
        "Jumlah minggu Moving Average",
        1,
        12,
        int(thresholds["forecast_window"]),
        1,
    )

    st.subheader("Kategori CF")
    tinggi_min = st.number_input(
        "Minimal Tinggi", 0.0, 1.0, float(categories["tinggi_min"]), 0.05
    )
    sedang_min = st.number_input(
        "Minimal Sedang", 0.0, 1.0, float(categories["sedang_min"]), 0.05
    )

    if st.button("Simpan pengaturan"):
        if sedang_min > tinggi_min:
            st.error("Ambang Sedang tidak boleh lebih besar dari ambang Tinggi.")
            return
        config["certainty_weights"] = {
            "E1": {"met_mb": mb_values["E1"], "met_md": md_values["E1"]},
            "E2": {"met_mb": mb_values["E2"], "met_md": md_values["E2"]},
            "E3": {"met_mb": mb_values["E3"], "met_md": md_values["E3"]},
            "not_met_mb": not_met_mb,
            "not_met_md": not_met_md,
        }
        config["evidence_thresholds"]["completeness"] = completeness
        config["evidence_thresholds"]["coefficient_variation"] = coefficient_variation
        config["evidence_thresholds"]["mape"] = mape_threshold
        config["evidence_thresholds"]["forecast_window"] = int(forecast_window)
        config["certainty_categories"] = {
            "tinggi_min": tinggi_min,
            "sedang_min": sedang_min,
        }
        save_config(config)
        st.success("Pengaturan berhasil disimpan.")


initialize_database(DB_PATH)
page = st.sidebar.radio(
    "Navigasi",
    ["Upload dan preprocessing", "Hasil", "Evaluasi", "Pengaturan"],
)

if page == "Upload dan preprocessing":
    render_upload_page()
elif page == "Hasil":
    render_results_page()
elif page == "Evaluasi":
    render_evaluation_page()
else:
    render_settings_page()
