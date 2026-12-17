---
title: MasakHemat AI
emoji: 🍳
colorFrom: yellow
colorTo: red
sdk: static
pinned: false
---

# MasakHemat AI

Sistem rekomendasi resep masakan rumahan Indonesia berdasarkan budget belanja, bahan utama (`ayam`, `tahu`, `tempe`, `sayur`, `telur`), dan bahan yang tersedia di rumah.

Model yang digunakan: **Hybrid Two-Stage (BM25 + TF-IDF + TruncatedSVD + Jaccard Retrieval → LightGBM LambdaRank Re-ranker)** terlatih pada 7.387 resep masakan Indonesia.

Source code & notebooks: https://github.com/bellbellyyaa05/aol-ai
