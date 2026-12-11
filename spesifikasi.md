Buat aplikasi web dengan Python, Streamlit, pandas, Plotly, dan SQLite untuk tugas
akhir: "Penerapan Metode Certainty Factor untuk Mengukur Tingkat Keyakinan Prediksi
Permintaan Barang pada Sistem Forecasting Berbasis CPFR" (objek: kafe).
UI berbahasa Indonesia.

LINGKUNGAN
.venv sudah ada (Windows PowerShell) dan paket streamlit, pandas, plotly, openpyxl,
pyyaml, pytest sudah terpasang. Gunakan .\.venv\Scripts\python untuk semua perintah.

PRINSIP
- Forecasting menghasilkan prediksi. Certainty Factor (CF) hanya menilai keyakinan
  dan TIDAK mengubah angka prediksi.
- CF bukan probabilitas prediksi benar. Tampilkan catatan ini di UI.
- Jangan hitung safety stock, reorder point, EOQ, jumlah pesanan, atau biaya.

INPUT (upload CSV/Excel)
Wajib: tanggal, id_barang, nama_barang, jumlah_permintaan
Opsional: kategori, satuan, stok

PREPROCESSING
- Validasi kolom dan tipe data, hapus baris duplikat persis, tolak nilai negatif.
- Tandai outlier, jangan hapus otomatis. Tandai minggu yang memiliki stok = 0.
- Agregasi per minggu (mulai Senin) per barang. Minggu tanpa catatan = kosong,
  bukan nol.
- Abaikan minggu terakhir jika datanya belum sampai hari Minggu.
- Tampilkan ringkasan hasil pembersihan.
- File salah format menampilkan pesan error yang jelas, aplikasi tidak crash.

FORECASTING
- Moving Average dari 4 minggu terisi terakhir (jumlahnya bisa diatur).
- Prediksi untuk 1 minggu setelah minggu lengkap terakhir; tampilkan tanggalnya.
- Jika data kurang, tampilkan "data belum cukup".

EVIDENCE (ambang dan bobot disimpan di config.yaml)
- E1 kelengkapan: minggu terisi pada 12 minggu terakhir >= 90%. Riwayat yang
  kurang dari 12 minggu dihitung kosong.
- E2 kestabilan: koefisien variasi pada window forecasting <= 0,20. Tidak dipakai
  jika rata-rata = 0 atau data kurang dari 2.
- E3 galat masa lalu: MAPE walk-forward <= 20% pada 4 minggu terakhir yang punya
  prediksi dan aktual > 0. Tidak dipakai jika belum ada 4 minggu seperti itu.
Terpenuhi (MB/MD): E1 0,8/0,2; E2 0,8/0,2; E3 0,6/0,2
Tidak terpenuhi: MB 0,2 dan MD 0,6

CERTAINTY FACTOR
- CF = MB - MD
- Gabungkan berurutan:
  keduanya >= 0 : a + b*(1-a)
  keduanya < 0  : a + b*(1+a)
  beda tanda    : (a+b) / (1 - min(|a|,|b|)), tangani pembagi nol
- Kategori: >= 0,80 Tinggi; 0,50 sampai < 0,80 Sedang; < 0,50 Rendah
- Jika tidak ada evidence yang bisa dihitung: "CF belum dapat dihitung".

EVALUASI
- Walk-forward: prediksi dan CF tiap minggu hanya memakai data sebelum minggu itu.
- MAE dan MSE per barang.
- prediksi > aktual = indikasi overstock; prediksi < aktual = indikasi stockout;
  sama = sesuai.
- Bandingkan rata-rata galat persentase per kategori CF.

DATABASE
- SQLite (modul sqlite3), file data/app.db, akses dipisah di database.py.
- Tabel: barang, permintaan, hasil_prediksi (prediksi, CF, rincian evidence,
  konfigurasi yang dipakai, waktu hitung).
- Unggah ulang data yang sama tidak boleh menggandakan data.

HALAMAN
1. Upload dan preprocessing
2. Hasil: barang, minggu, prediksi, satuan, CF, kategori, rincian evidence
3. Evaluasi: grafik aktual vs prediksi, distribusi CF, MAE, MSE
4. Pengaturan: ubah MB, MD (rentang 0 sampai 1), ambang evidence, kategori CF
Sediakan ekspor hasil ke CSV.

STRUKTUR
app.py, preprocessing.py, forecasting.py, certainty.py, evaluation.py,
database.py, config.yaml, tests/, requirements.txt, README.md.
Data contoh berlabel dummy: minimal 24 minggu, 3 barang (stabil, fluktuatif,
banyak kosong).

TES (pytest)
- Moving Average [20,22,21,25] = 22
- Gabungan CF [0,6; 0,6; 0,4] = 0,904
- Kasus CF negatif dan campuran
- Tidak ada kebocoran data pada walk-forward
- Unggah ulang tidak menggandakan data

Kerjakan bertahap: struktur dan logika beserta tes, jalankan tes, baru buat UI.