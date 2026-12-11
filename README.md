# Forecasting CPFR Kafe

Proyek aplikasi forecasting permintaan barang berbasis Streamlit dan metode
Certainty Factor.

## Jalankan tes

```powershell
.\.venv\Scripts\python -m pytest -q
```

## Jalankan aplikasi

```powershell
.\.venv\Scripts\python -m streamlit run app.py
```

Aplikasi menyediakan empat halaman: Upload dan preprocessing, Hasil Forecast,
Evaluasi, dan Pengaturan.

Data contoh tersedia di `data/contoh_permintaan_kafe.csv`.

Tatacara lengkap untuk menjalankan aplikasi di komputer lain tersedia dalam
`README!.txt`, baik dengan VS Code maupun tanpa VS Code.
