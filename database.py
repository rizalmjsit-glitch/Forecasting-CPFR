import os
os.makedirs("data", exist_ok=True)

import json
import sqlite3
from pathlib import Path
from typing import Iterable, Mapping, Optional

import pandas as pd
import numpy as np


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


def get_connection(db_path: str | Path = "data/app.db") -> sqlite3.Connection:
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path)
    connection.row_factory = sqlite3.Row
    return connection


def initialize_database(db_path: str | Path = "data/app.db") -> None:
    with get_connection(db_path) as connection:
        connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS barang (
                id_barang TEXT PRIMARY KEY,
                nama_barang TEXT NOT NULL,
                kategori TEXT,
                satuan TEXT
            );

            CREATE TABLE IF NOT EXISTS permintaan (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                id_barang TEXT NOT NULL,
                tanggal DATE NOT NULL,
                minggu DATE NOT NULL,
                jumlah_permintaan REAL NOT NULL,
                stok REAL,
                UNIQUE(id_barang, tanggal, jumlah_permintaan)
            );

            CREATE TABLE IF NOT EXISTS hasil_prediksi (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                id_barang TEXT NOT NULL,
                minggu DATE NOT NULL,
                prediksi REAL,
                cf REAL,
                rincian_evidence TEXT,
                konfigurasi TEXT,
                waktu_hitung TEXT NOT NULL,
                UNIQUE(id_barang, minggu)
            );
            """
        )


def insert_raw_requests(
    df,
    db_path: str | Path = "data/app.db",
) -> int:
    initialize_database(db_path)
    inserted = 0
    with get_connection(db_path) as connection:
        for row in df.to_dict(orient="records"):
            try:
                connection.execute(
                    """
                    INSERT INTO barang (id_barang, nama_barang, kategori, satuan)
                    VALUES (?, ?, ?, ?)
                    ON CONFLICT(id_barang) DO UPDATE SET
                        nama_barang = COALESCE(excluded.nama_barang, barang.nama_barang),
                        kategori = COALESCE(excluded.kategori, barang.kategori),
                        satuan = COALESCE(excluded.satuan, barang.satuan)
                    """,
                    (
                        str(row["id_barang"]),
                        str(row.get("nama_barang") or row["id_barang"]),
                        None if pd.isna(row.get("kategori")) else str(row["kategori"]),
                        None if pd.isna(row.get("satuan")) else str(row["satuan"]),
                    ),
                )
                cursor = connection.execute(
                    """
                    INSERT OR IGNORE INTO permintaan
                    (id_barang, tanggal, minggu, jumlah_permintaan, stok)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (
                        str(row["id_barang"]),
                        str(row["tanggal"]),
                        str(row.get("minggu", row["tanggal"])),
                        float(row["jumlah_permintaan"]),
                        None if row.get("stok") is None else float(row["stok"]),
                    ),
                )
                inserted += cursor.rowcount
            except (KeyError, TypeError, ValueError):
                continue
    return inserted


def save_prediction(
    item_id: str,
    minggu,
    prediksi: Optional[float],
    cf: Optional[float],
    rincian_evidence: Mapping,
    konfigurasi: Mapping,
    db_path: str | Path = "data/app.db",
    waktu_hitung: Optional[str] = None,
) -> int:
    initialize_database(db_path)
    if waktu_hitung is None:
        waktu_hitung = pd.Timestamp.now().isoformat()
    minggu_text = pd.Timestamp(minggu).strftime("%Y-%m-%d")

    with get_connection(db_path) as connection:
        cursor = connection.execute(
            """
            INSERT INTO hasil_prediksi
                (id_barang, minggu, prediksi, cf, rincian_evidence, konfigurasi, waktu_hitung)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(id_barang, minggu) DO UPDATE SET
                prediksi = excluded.prediksi,
                cf = excluded.cf,
                rincian_evidence = excluded.rincian_evidence,
                konfigurasi = excluded.konfigurasi,
                waktu_hitung = excluded.waktu_hitung
            """,
            (
                str(item_id),
                minggu_text,
                None if prediksi is None else float(prediksi),
                None if cf is None else float(cf),
                json.dumps(json_safe(rincian_evidence), ensure_ascii=False),
                json.dumps(json_safe(konfigurasi), ensure_ascii=False),
                str(waktu_hitung),
            ),
        )
        return cursor.rowcount


def get_predictions(db_path: str | Path = "data/app.db") -> pd.DataFrame:
    initialize_database(db_path)
    with get_connection(db_path) as connection:
        rows = connection.execute(
            """
            SELECT hp.*, b.nama_barang, b.kategori, b.satuan
            FROM hasil_prediksi hp
            LEFT JOIN barang b ON b.id_barang = hp.id_barang
            ORDER BY hp.minggu, hp.id_barang
            """
        ).fetchall()
    if not rows:
        return pd.DataFrame(
            columns=[
                "id_barang",
                "nama_barang",
                "kategori",
                "satuan",
                "minggu",
                "prediksi",
                "cf",
                "rincian_evidence",
                "konfigurasi",
                "waktu_hitung",
            ]
        )
    return pd.DataFrame([dict(row) for row in rows])


def get_requests(db_path: str | Path = "data/app.db") -> pd.DataFrame:
    initialize_database(db_path)
    with get_connection(db_path) as connection:
        rows = connection.execute(
            """
            SELECT p.*, b.nama_barang, b.kategori, b.satuan
            FROM permintaan p
            LEFT JOIN barang b ON b.id_barang = p.id_barang
            ORDER BY p.tanggal, p.id_barang
            """
        ).fetchall()
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame([dict(row) for row in rows])
