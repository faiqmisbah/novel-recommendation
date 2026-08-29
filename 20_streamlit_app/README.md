# 20 - Novel Recommender Streamlit App

Prototype aplikasi untuk penelitian Novel Recommender System.

## Model

Hybrid Recommendation:

Hybrid Score =
0.90 × Collaborative Signal
+
0.10 × Content Signal

## Struktur

- `build_artifacts.py` — membuat artefak aplikasi satu kali.
- `recommender_engine.py` — engine rekomendasi.
- `app.py` — antarmuka Streamlit.
- `artifacts/` — data/artefak yang digunakan aplikasi.

## Instalasi

```powershell
pip install -r requirements.txt
```

## Langkah 1 — Build artifact

Jalankan dari folder `20_streamlit_app`:

```powershell
python build_artifacts.py
```

Proses ini membaca dataset corrected dan membuat TF-IDF matrix.

## Langkah 2 — Jalankan aplikasi

```powershell
streamlit run app.py
```

Browser akan membuka aplikasi Streamlit.

## Cara menggunakan

1. Cari judul novel.
2. Pilih 1–5 novel yang disukai.
3. Klik `Get Recommendations`.
4. Sistem menghasilkan Top-10 rekomendasi.
5. Novel yang sudah dipilih tidak akan direkomendasikan kembali.

## Catatan penelitian

Prototype ini menggunakan konfigurasi Hybrid alpha=0.90 yang telah
digunakan pada eksperimen penelitian.

Prototype bukan training ulang model penelitian dan tidak mengubah
dataset final.
