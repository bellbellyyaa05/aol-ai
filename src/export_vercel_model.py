import gzip
import json
import os
import sys
import joblib
import numpy as np

sys.path.insert(0, r"d:\AOL-AI")

MODEL_PATH = r"d:\AOL-AI\models\recommender_model.joblib"
OUT_META = r"d:\AOL-AI\models\vercel_meta.json.gz"
OUT_ARRAYS = r"d:\AOL-AI\models\vercel_arrays.npz"

bundle = joblib.load(MODEL_PATH)
df = bundle["recipes_df"].reset_index(drop=True)
tfidf = bundle["tfidf_vectorizer"]
tfidf_matrix = bundle["tfidf_matrix"].tocsr()
svd = bundle["svd_model"]
svd_matrix = bundle["svd_matrix"].astype(np.float32)
bm25 = bundle["bm25_model"]
ranker = bundle["lgbm_ranker"]
feature_cols = bundle["feature_cols"]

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

# 2. LightGBM exact tree dump (only ~5 trees!)
lgbm_dump = ranker.booster_.dump_model()
trees = [t["tree_structure"] for t in lgbm_dump["tree_info"]]

# 3. BM25 compact inverted index (token -> list of [doc_id, tf])
inv_index = {}
for doc_id, freq_dict in enumerate(bm25.doc_freqs):
    for tok, tf in freq_dict.items():
        inv_index.setdefault(tok, []).append([doc_id, int(tf)])

# 4. TF-IDF vocabulary & idf
vocab = {k: int(v) for k, v in tfidf.vocabulary_.items()}

meta = {
    "recipes": recipes,
    "feature_cols": feature_cols,
    "trees": trees,
    "tfidf_vocab": vocab,
    "bm25_idf": {k: round(float(v), 6) for k, v in bm25.idf.items()},
    "bm25_avgdl": float(bm25.avgdl),
    "bm25_k1": float(bm25.k1),
    "bm25_b": float(bm25.b),
    "bm25_inv": inv_index,
}

with gzip.open(OUT_META, "wt", encoding="utf-8", compresslevel=9) as fh:
    json.dump(meta, fh, ensure_ascii=False, separators=(",", ":"))

# Normalize svd_matrix rows once for ultra-fast cosine similarity via single dot product
svd_norms = np.linalg.norm(svd_matrix, axis=1, keepdims=True)
svd_norms[svd_norms == 0] = 1.0
svd_normed = (svd_matrix / svd_norms).astype(np.float16)

np.savez_compressed(
    OUT_ARRAYS,
    tfidf_data=tfidf_matrix.data.astype(np.float32),
    tfidf_indices=tfidf_matrix.indices.astype(np.int32),
    tfidf_indptr=tfidf_matrix.indptr.astype(np.int32),
    tfidf_idf=tfidf.idf_.astype(np.float32),
    svd_components=svd.components_.astype(np.float32),
    svd_normed=svd_normed,
    bm25_doc_len=np.array(bm25.doc_len, dtype=np.int16),
)

meta_mb = os.path.getsize(OUT_META) / (1024 * 1024)
arr_mb = os.path.getsize(OUT_ARRAYS) / (1024 * 1024)
print(f"Exported Vercel bundle:")
print(f"  {OUT_META}: {meta_mb:.2f} MB")
print(f"  {OUT_ARRAYS}: {arr_mb:.2f} MB")
print(f"  Total: {meta_mb + arr_mb:.2f} MB | Trees: {len(trees)}")
