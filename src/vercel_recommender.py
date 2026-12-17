import gzip
import json
import math
import os
import re
import numpy as np

from src.preprocessing import SMALL_PANTRY, normalize_user_ingredients


def _eval_tree(node: dict, feats: list) -> float:
    """Evaluasi 1 decision tree hasil dump LightGBM."""
    while "leaf_value" not in node:
        val = feats[node["split_feature"]]
        thresh = node["threshold"]
        if val <= thresh:
            node = node["left_child"]
        else:
            node = node["right_child"]
    return float(node["leaf_value"])


class LightRecipeRecommender:
    """Runtime inferensi ringan (hanya NumPy + stdlib) untuk deploy serverless Vercel."""

    def __init__(self, meta_path: str, arrays_path: str):
        with gzip.open(meta_path, "rt", encoding="utf-8") as fh:
            meta = json.load(fh)

        self.recipes = meta["recipes"]
        self.n_docs = len(self.recipes)
        self.recipe_ing_sets = [set(r["ic"]) for r in self.recipes]
        self.trees = meta["trees"]
        self.tfidf_vocab = meta["tfidf_vocab"]
        self.n_vocab = len(self.tfidf_vocab)
        self.bm25_idf = meta["bm25_idf"]
        self.bm25_avgdl = float(meta["bm25_avgdl"])
        self.bm25_k1 = float(meta["bm25_k1"])
        self.bm25_b = float(meta["bm25_b"])
        self.bm25_inv = meta["bm25_inv"]

        arr = np.load(arrays_path)
        self.tfidf_data = arr["tfidf_data"].astype(np.float32)
        self.tfidf_indices = arr["tfidf_indices"]
        self.tfidf_indptr = arr["tfidf_indptr"]
        self.tfidf_idf = arr["tfidf_idf"].astype(np.float32)
        self.svd_components = arr["svd_components"].astype(np.float32)
        self.svd_normed = arr["svd_normed"].astype(np.float32)
        self.bm25_doc_len = arr["bm25_doc_len"].astype(np.float32)

        # Precompute index per bahan utama
        self.cat_indices = {}
        for cat in ("ayam", "tahu", "tempe", "sayur", "telur"):
            self.cat_indices[cat] = np.array(
                [i for i, r in enumerate(self.recipes) if cat in r["u"]],
                dtype=np.int32,
            )

    def _bm25_scores(self, tokens: list) -> np.ndarray:
        scores = np.zeros(self.n_docs, dtype=np.float32)
        k1 = self.bm25_k1
        b = self.bm25_b
        avgdl = self.bm25_avgdl
        for tok in tokens:
            idf = self.bm25_idf.get(tok)
            if idf is None:
                continue
            postings = self.bm25_inv.get(tok)
            if not postings:
                continue
            for doc_id, tf in postings:
                dl = self.bm25_doc_len[doc_id]
                denom = tf + k1 * (1.0 - b + b * dl / avgdl)
                scores[doc_id] += idf * (tf * (k1 + 1.0) / denom)
        return scores

    def _tfidf_and_svd_scores(self, q_text: str):
        # Tokenisasi default TfidfVectorizer: r'(?u)\b\w\w+\b' + ngram (1, 2) + sublinear_tf
        raw_tokens = re.findall(r"(?u)\b\w\w+\b", q_text.lower())
        terms = list(raw_tokens)
        for i in range(len(raw_tokens) - 1):
            terms.append(f"{raw_tokens[i]} {raw_tokens[i + 1]}")

        counts = {}
        for t in terms:
            idx = self.tfidf_vocab.get(t)
            if idx is not None:
                counts[idx] = counts.get(idx, 0) + 1

        if not counts:
            zeros = np.zeros(self.n_docs, dtype=np.float32)
            return zeros, zeros

        q_vec = np.zeros(self.n_vocab, dtype=np.float32)
        for idx, c in counts.items():
            q_vec[idx] = (1.0 + math.log(c)) * self.tfidf_idf[idx]

        q_norm = float(np.linalg.norm(q_vec))
        if q_norm > 0:
            q_vec /= q_norm

        # Sparse CSR dot product: tfidf_matrix @ q_vec (baris tfidf_matrix sudah L2-normalized)
        # Hitung hanya untuk semua dokumen dengan vectorized reduceat / loop ringan
        prod = self.tfidf_data * q_vec[self.tfidf_indices]
        starts = self.tfidf_indptr[:-1]
        ends = self.tfidf_indptr[1:]
        # Prefix sum cepat di NumPy (tanpa scipy!)
        csum = np.empty(len(prod) + 1, dtype=np.float32)
        csum[0] = 0.0
        np.cumsum(prod, out=csum[1:])
        tfidf_scores = csum[ends] - csum[starts]

        # SVD cosine similarity
        q_svd = self.svd_components @ q_vec
        q_svd_norm = float(np.linalg.norm(q_svd))
        if q_svd_norm > 0:
            svd_scores = self.svd_normed @ (q_svd / q_svd_norm)
        else:
            svd_scores = np.zeros(self.n_docs, dtype=np.float32)

        return tfidf_scores, svd_scores

    def _predict_lgbm(self, feat_rows: list) -> np.ndarray:
        preds = np.zeros(len(feat_rows), dtype=np.float64)
        for i, feats in enumerate(feat_rows):
            s = 0.0
            for tree in self.trees:
                s += _eval_tree(tree, feats)
            preds[i] = s
        return preds

    def recommend(
        self,
        budget: int,
        bahan_utama: str,
        pantry_ingredients: list,
        top_k: int = 8,
        candidate_pool: int = 150,
    ) -> dict:
        cat = str(bahan_utama).strip().lower()
        if cat == "tampe":
            cat = "tempe"
        if cat not in self.cat_indices:
            raise ValueError(f"Bahan utama tidak valid: {bahan_utama}. Pilih: ayam, tahu, tempe, sayur, telur.")

        budget = max(int(budget), 1000)
        clean_pantry = normalize_user_ingredients(pantry_ingredients or [])
        pantry_set = set(clean_pantry)

        query_terms = list(clean_pantry)
        if cat != "sayur" and cat not in pantry_set:
            query_terms.append(cat)
        if not query_terms:
            query_terms = [cat]

        q_text = " ".join(query_terms)
        bm25_scores = self._bm25_scores(q_text.split())
        tfidf_scores, svd_scores = self._tfidf_and_svd_scores(q_text)

        pool_idx = self.cat_indices[cat]
        within_budget = []
        near_budget = []

        for idx in pool_idx:
            r = self.recipes[idx]
            cmap = r["cm"]
            missing = self.recipe_ing_sets[idx].difference(pantry_set)
            est_belanja = int(round(sum(cmap.get(m, 1500) for m in missing) / 500.0) * 500)
            est_total = int(r["p"])

            if est_belanja <= budget:
                within_budget.append(idx)
            elif est_belanja <= budget * 1.25 or est_total <= budget * 1.25:
                near_budget.append(idx)

        budget_relaxed = False
        if len(within_budget) >= top_k:
            eligible_idx = np.array(within_budget, dtype=np.int32)
        elif len(within_budget) > 0:
            eligible_idx = np.array(within_budget + near_budget, dtype=np.int32)
            budget_relaxed = len(within_budget) < top_k
        elif len(near_budget) > 0:
            eligible_idx = np.array(near_budget, dtype=np.int32)
            budget_relaxed = True
        else:
            prices = np.array([self.recipes[i]["p"] for i in pool_idx], dtype=np.int32)
            eligible_idx = pool_idx[np.argsort(prices)[:candidate_pool]]
            budget_relaxed = True

        # Stage 1 retrieval
        if len(eligible_idx) > candidate_pool:
            b_sub = bm25_scores[eligible_idx]
            b_norm = b_sub / (float(b_sub.max()) + 1e-9)
            j_sub = np.array([
                len(self.recipe_ing_sets[i].intersection(pantry_set)) / max(len(self.recipe_ing_sets[i].union(pantry_set)), 1)
                for i in eligible_idx
            ], dtype=np.float32)
            pre_score = (
                0.35 * j_sub
                + 0.35 * b_norm
                + 0.20 * tfidf_scores[eligible_idx]
                + 0.10 * svd_scores[eligible_idx]
            )
            top_local = np.argsort(pre_score)[::-1][:candidate_pool]
            cand_idx = eligible_idx[top_local]
        else:
            cand_idx = eligible_idx

        # Stage 2: Feature extraction + LightGBM tree ranking
        bm25_cand = bm25_scores[cand_idx]
        bm25_max = float(bm25_cand.max()) if len(bm25_cand) > 0 and bm25_cand.max() > 0 else 1.0
        n_pantry = max(len(pantry_set), 1)
        safe_budget = max(float(budget), 1000.0)

        feat_rows = []
        est_belanjas = []
        for pos, idx in enumerate(cand_idx):
            r = self.recipes[idx]
            ing_set = self.recipe_ing_sets[idx]
            cmap = r["cm"]
            n_ing = max(len(ing_set), 1)

            matched = ing_set.intersection(pantry_set)
            missing = ing_set.difference(pantry_set)
            missing_core = [m for m in missing if m not in SMALL_PANTRY]

            union_len = max(len(ing_set.union(pantry_set)), 1)
            jaccard = len(matched) / union_len
            recipe_cov = len(matched) / n_ing
            pantry_use = len(matched) / n_pantry

            est_b_raw = sum(cmap.get(m, 1500) for m in missing)
            est_total = float(r["p"])
            loves = float(r["lv"])

            feat_rows.append([
                float(bm25_cand[pos]) / bm25_max,
                float(tfidf_scores[idx]),
                float(svd_scores[idx]),
                jaccard,
                recipe_cov,
                pantry_use,
                float(len(missing)),
                float(len(missing_core)),
                min(est_b_raw / safe_budget, 3.0),
                min(est_total / safe_budget, 3.0),
                1.0 if est_total <= safe_budget else 0.0,
                math.log1p(max(loves, 0.0)),
                float(n_ing),
            ])
            est_belanjas.append(int(round(est_b_raw / 500.0) * 500))

        rank_scores = self._predict_lgbm(feat_rows)

        # Urutkan: fits_budget desc, lalu rank_score desc
        order = sorted(
            range(len(cand_idx)),
            key=lambda i: (1 if est_belanjas[i] <= budget else 0, rank_scores[i]),
            reverse=True,
        )

        results = []
        seen_titles = set()
        for pos in order:
            idx = int(cand_idx[pos])
            r = self.recipes[idx]
            tkey = r["t"].strip().lower()
            if tkey in seen_titles:
                continue
            seen_titles.add(tkey)

            ing_clean = r["ic"]
            cmap = r["cm"]
            owned = [i for i in ing_clean if i in pantry_set]
            missing = [i for i in ing_clean if i not in pantry_set]
            missing_details = [
                {"name": m, "estimasi_harga": int(cmap.get(m, 1500))}
                for m in missing
            ]
            match_pct = int(round((len(owned) / max(len(ing_clean), 1)) * 100))

            results.append({
                "recipe_id": int(r["id"]),
                "title": r["t"],
                "bahan_utama": r["u"],
                "estimasi_harga_total": int(r["p"]),
                "estimasi_belanja": int(est_belanjas[pos]),
                "fits_budget": bool(est_belanjas[pos] <= budget),
                "match_percent": match_pct,
                "owned_ingredients": owned,
                "missing_ingredients": missing_details,
                "ingredients_raw": r["ir"],
                "steps": r["st"],
                "loves": int(r["lv"]),
                "score": round(float(rank_scores[pos]), 4),
            })
            if len(results) >= top_k:
                break

        return {
            "query": {
                "budget": budget,
                "bahan_utama": cat,
                "pantry_normalized": clean_pantry,
            },
            "total_candidates": int(len(eligible_idx)),
            "budget_relaxed": budget_relaxed,
            "recommendations": results,
        }
