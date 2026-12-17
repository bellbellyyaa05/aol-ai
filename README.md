---
title: MasakHemat AI
emoji: 🍳
colorFrom: yellow
colorTo: red
sdk: docker
app_port: 7860
---

# MasakHemat AI — Rekomendasi Resep Berbasis Budget & Stok Bahan

Sistem rekomendasi resep masakan rumahan Indonesia berdasarkan budget belanja, bahan utama (`ayam`, `tahu`, `tempe`, `sayur`, `telur`), dan bahan yang sudah tersedia di rumah.

## Struktur Folder

- `dataset-resep/` — dataset mentah resep Cookpad Indonesia
- `notebooks/01_eda_preprocessing.ipynb` — EDA, pembersihan bahan, pelabelan bahan utama, estimasi harga pasar
- `notebooks/02_modeling_evaluation.ipynb` — perbandingan 5 model rekomendasi & training model terbaik
- `src/preprocessing.py` — normalisasi nama bahan Indonesia & kalkulasi estimasi harga
- `src/recommender.py` — kelas inferensi model hybrid penuh
- `src/vercel_recommender.py` — runtime inferensi ringan (NumPy + stdlib) untuk produksi
- `data/` — hasil data bersih (`recipes_clean.csv`) & daftar opsi checkbox (`pantry_options.json`)
- `models/` — artefak model terlatih (`recommender_model.joblib`, `vercel_meta.json.gz`, `vercel_arrays.npz`)
- `mockup/index.html` — mockup UI interaktif
- `app.py` & `static/index.html` — aplikasi web FastAPI + frontend
- `Dockerfile` — konfigurasi deploy Hugging Face Spaces / Docker

## Ringkasan Model

Setelah membandingkan 5 pendekatan (Jaccard Overlap, TF-IDF + Cosine, Okapi BM25, TruncatedSVD/LSA, dan Hybrid Multi-Stage), model terbaik yang dipakai adalah **Hybrid Two-Stage (BM25 + TF-IDF + SVD + Jaccard Retrieval → LightGBM LambdaRank Re-ranker)**:

- **NDCG@5**: `0.9710`
- **Precision@5**: `0.9451`
- **Budget Compliance@5**: `100%`
- **Rata-rata latensi**: `~48 ms`

## Cara Menjalankan Lokal

```bash
pip install -r requirements.txt
uvicorn app:app --reload --port 7860
```

Lalu buka `http://127.0.0.1:7860` di browser.
