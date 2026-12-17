import gzip
import json
import os
import sys
import joblib
import numpy as np

sys.path.insert(0, r"d:\AOL-AI")
from src.preprocessing import SYNONYM_MAP, SMALL_PANTRY, UNITS, PREP_WORDS

MODEL_PATH = r"d:\AOL-AI\models\recommender_model.joblib"
OPTIONS_PATH = r"d:\AOL-AI\data\pantry_options.json"
OUT_DIR = r"d:\AOL-AI\hf_space"
os.makedirs(OUT_DIR, exist_ok=True)

bundle = joblib.load(MODEL_PATH)
df = bundle["recipes_df"].reset_index(drop=True)
tfidf = bundle["tfidf_vectorizer"]
tfidf_matrix = bundle["tfidf_matrix"].tocsc()
svd = bundle["svd_model"]
svd_matrix = bundle["svd_matrix"].astype(np.float32)
bm25 = bundle["bm25_model"]
ranker = bundle["lgbm_ranker"]

with open(OPTIONS_PATH, encoding="utf-8") as fh:
    pantry_options = json.load(fh)

# 1. Recipes compact records
recipes = []
for idx, row in df.iterrows():
    recipes.append({
        "id": int(row["recipe_id"]),
        "t": str(row["title"]),
        "u": str(row["bahan_utama"]).split(","),
        "ic": json.loads(row["ingredients_clean_json"]),
        "cm": bundle["recipe_cost_maps"][idx],
        "ir": json.loads(row["ingredients_raw_json"]),
        "st": json.loads(row["steps_json"]),
        "p": int(row["estimasi_harga"]),
        "lv": int(row["loves"]),
    })

# 2. LightGBM exact tree dump
trees = [t["tree_structure"] for t in ranker.booster_.dump_model()["tree_info"]]

# 3. BM25 inverted index
bm25_inv = {}
for doc_id, freq_dict in enumerate(bm25.doc_freqs):
    for tok, tf in freq_dict.items():
        bm25_inv.setdefault(tok, []).append([doc_id, int(tf)])

# 4. TF-IDF inverted postings (term -> [doc_id, weight_int16_scaled]) for ultra-fast JS cosine
tfidf_inv = {}
tfidf_idf = {}
for term, col_idx in tfidf.vocabulary_.items():
    col = tfidf_matrix.getcol(col_idx)
    if col.nnz == 0:
        continue
    rows = col.indices.tolist()
    vals = [round(float(v), 4) for v in col.data]
    tfidf_inv[term] = [rows, vals]
    tfidf_idf[term] = round(float(tfidf.idf_[col_idx]), 5)

# 5. Quantize SVD matrices to int8 [-127, 127] so browser download is tiny (< 500 KB gzipped!)
svd_norms = np.linalg.norm(svd_matrix, axis=1, keepdims=True)
svd_norms[svd_norms == 0] = 1.0
svd_normed = svd_matrix / svd_norms  # (7387, 64), values in [-1, 1]
svd_doc_q = np.clip(np.round(svd_normed * 127.0), -127, 127).astype(np.int8)

svd_comp = svd.components_.astype(np.float32)  # (64, n_vocab)
comp_max = float(np.abs(svd_comp).max()) + 1e-9
svd_comp_q = np.clip(np.round((svd_comp / comp_max) * 127.0), -127, 127).astype(np.int8)

# Export binary SVD payload (header JSON + raw int8 bytes)
svd_bin_path = os.path.join(OUT_DIR, "svd_data.bin.gz")
with gzip.open(svd_bin_path, "wb", compresslevel=9) as fh:
    fh.write(svd_doc_q.tobytes())
    fh.write(svd_comp_q.tobytes())

vocab = {k: int(v) for k, v in tfidf.vocabulary_.items()}

meta = {
    "pantry_options": pantry_options,
    "synonym_map": SYNONYM_MAP,
    "small_pantry": sorted(SMALL_PANTRY),
    "units": sorted(set(UNITS)),
    "prep_words": sorted(set(PREP_WORDS)),
    "recipes": recipes,
    "trees": trees,
    "bm25_idf": {k: round(float(v), 5) for k, v in bm25.idf.items()},
    "bm25_doc_len": [int(x) for x in bm25.doc_len],
    "bm25_avgdl": round(float(bm25.avgdl), 5),
    "bm25_k1": float(bm25.k1),
    "bm25_b": float(bm25.b),
    "bm25_inv": bm25_inv,
    "tfidf_vocab": vocab,
    "tfidf_idf": tfidf_idf,
    "tfidf_inv": tfidf_inv,
    "svd_meta": {
        "n_docs": int(svd_doc_q.shape[0]),
        "n_comp": int(svd_doc_q.shape[1]),
        "n_vocab": int(svd_comp_q.shape[1]),
        "comp_scale": comp_max / 127.0,
    },
}

meta_path = os.path.join(OUT_DIR, "model_data.json.gz")
with gzip.open(meta_path, "wt", encoding="utf-8", compresslevel=9) as fh:
    json.dump(meta, fh, ensure_ascii=False, separators=(",", ":"))

m_mb = os.path.getsize(meta_path) / (1024 * 1024)
s_mb = os.path.getsize(svd_bin_path) / (1024 * 1024)
print(f"Static HF Space bundle exported:")
print(f"  model_data.json.gz : {m_mb:.2f} MB")
print(f"  svd_data.bin.gz    : {s_mb:.2f} MB")
print(f"  Total              : {m_mb + s_mb:.2f} MB")
