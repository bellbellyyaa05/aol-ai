import json
import os
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

from src.preprocessing import SMALL_PANTRY, normalize_user_ingredients


FEATURE_COLUMNS = [
    "bm25_norm",
    "tfidf_cos",
    "svd_cos",
    "jaccard",
    "recipe_coverage",
    "pantry_usage",
    "missing_count",
    "missing_core_count",
    "belanja_ratio",
    "total_ratio",
    "total_within_budget",
    "log_loves",
    "n_ingredients",
]


def compute_pair_features(
    pantry_set: set,
    budget: float,
    cand_indices: np.ndarray,
    recipes_df: pd.DataFrame,
    recipe_ing_sets: list,
    recipe_cost_maps: list,
    bm25_scores: np.ndarray,
    tfidf_scores: np.ndarray,
    svd_scores: np.ndarray,
) -> pd.DataFrame:
    """Hitung fitur ranking untuk pasangan (query user, kandidat resep)."""
    bm25_cand = bm25_scores[cand_indices]
    bm25_max = float(bm25_cand.max()) if len(bm25_cand) > 0 and bm25_cand.max() > 0 else 1.0
    n_pantry = max(len(pantry_set), 1)
    safe_budget = max(float(budget), 1000.0)

    rows = []
    for pos, idx in enumerate(cand_indices):
        ing_set = recipe_ing_sets[idx]
        cost_map = recipe_cost_maps[idx]
        n_ing = max(len(ing_set), 1)

        matched = ing_set.intersection(pantry_set)
        missing = ing_set.difference(pantry_set)
        missing_core = [m for m in missing if m not in SMALL_PANTRY]

        union_len = max(len(ing_set.union(pantry_set)), 1)
        jaccard = len(matched) / union_len
        recipe_cov = len(matched) / n_ing
        pantry_use = len(matched) / n_pantry

        est_belanja = sum(cost_map.get(m, 1500) for m in missing)
        est_total = float(recipes_df.at[idx, "estimasi_harga"])
        loves = float(recipes_df.at[idx, "loves"])

        rows.append({
            "idx": int(idx),
            "bm25_norm": float(bm25_cand[pos]) / bm25_max,
            "tfidf_cos": float(tfidf_scores[idx]),
            "svd_cos": float(svd_scores[idx]),
            "jaccard": jaccard,
            "recipe_coverage": recipe_cov,
            "pantry_usage": pantry_use,
            "missing_count": float(len(missing)),
            "missing_core_count": float(len(missing_core)),
            "belanja_ratio": min(est_belanja / safe_budget, 3.0),
            "total_ratio": min(est_total / safe_budget, 3.0),
            "total_within_budget": 1.0 if est_total <= safe_budget else 0.0,
            "log_loves": float(np.log1p(max(loves, 0.0))),
            "n_ingredients": float(n_ing),
            "estimasi_belanja": int(round(est_belanja / 500.0) * 500),
        })

    return pd.DataFrame(rows)


class RecipeRecommender:
    """Sistem rekomendasi resep hybrid: BM25 + TF-IDF + SVD + LightGBM Ranker."""

    def __init__(self, model_path: str):
        bundle = joblib.load(model_path)
        self.df = bundle["recipes_df"].reset_index(drop=True)
        self.recipe_ing_sets = bundle["recipe_ing_sets"]
        self.recipe_cost_maps = bundle["recipe_cost_maps"]
        self.tfidf = bundle["tfidf_vectorizer"]
        self.tfidf_matrix = bundle["tfidf_matrix"]
        self.svd = bundle["svd_model"]
        self.svd_matrix = bundle["svd_matrix"]
        self.bm25 = bundle["bm25_model"]
        self.ranker = bundle["lgbm_ranker"]
        self.feature_cols = bundle["feature_cols"]

        # Precompute index per bahan utama untuk filter cepat
        self.cat_indices = {}
        for cat in ("ayam", "tahu", "tempe", "sayur", "telur"):
            mask = self.df["bahan_utama"].apply(lambda s: cat in str(s).split(","))
            self.cat_indices[cat] = np.where(mask.values)[0]

    def _compute_query_vectors(self, query_ingredients: list):
        q_text = " ".join(query_ingredients)
        q_tokens = q_text.split()

        bm25_scores = np.array(self.bm25.get_scores(q_tokens), dtype=np.float32)
        q_tfidf = self.tfidf.transform([q_text])
        tfidf_scores = cosine_similarity(q_tfidf, self.tfidf_matrix).ravel().astype(np.float32)
        q_svd = self.svd.transform(q_tfidf)
        svd_scores = cosine_similarity(q_svd, self.svd_matrix).ravel().astype(np.float32)
        return bm25_scores, tfidf_scores, svd_scores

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

        # Query gabungan untuk retrieval (ikutkan bahan utama kalau user belum mencentangnya)
        query_terms = list(clean_pantry)
        if cat != "sayur" and cat not in pantry_set:
            query_terms.append(cat)
        if not query_terms:
            query_terms = [cat]

        bm25_scores, tfidf_scores, svd_scores = self._compute_query_vectors(query_terms)

        # Stage 1: filter bahan utama & budget
        pool_idx = self.cat_indices[cat]
        within_budget = []
        near_budget = []

        for idx in pool_idx:
            cost_map = self.recipe_cost_maps[idx]
            missing = self.recipe_ing_sets[idx].difference(pantry_set)
            est_belanja = int(round(sum(cost_map.get(m, 1500) for m in missing) / 500.0) * 500)
            est_total = int(self.df.at[idx, "estimasi_harga"])

            # Utamakan resep yang biaya belanjanya <= budget
            if est_belanja <= budget:
                within_budget.append(idx)
            elif est_belanja <= budget * 1.25 or est_total <= budget * 1.25:
                near_budget.append(idx)

        budget_relaxed = False
        if len(within_budget) >= top_k:
            eligible_idx = np.array(within_budget, dtype=int)
        elif len(within_budget) > 0:
            eligible_idx = np.array(within_budget + near_budget, dtype=int)
            budget_relaxed = len(within_budget) < top_k
        elif len(near_budget) > 0:
            eligible_idx = np.array(near_budget, dtype=int)
            budget_relaxed = True
        else:
            # Fallback: ambil resep paling murah di kategori tersebut
            prices = self.df.loc[pool_idx, "estimasi_harga"].values
            cheapest = pool_idx[np.argsort(prices)[:candidate_pool]]
            eligible_idx = np.array(cheapest, dtype=int)
            budget_relaxed = True

        # Retrieval top candidate_pool berdasarkan skor gabungan leksikal + overlap + semantik
        if len(eligible_idx) > candidate_pool:
            b_sub = bm25_scores[eligible_idx]
            b_norm = b_sub / (b_sub.max() + 1e-9)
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

        # Stage 2: Re-ranking dengan LightGBM Ranker
        feat_df = compute_pair_features(
            pantry_set=pantry_set,
            budget=budget,
            cand_indices=cand_idx,
            recipes_df=self.df,
            recipe_ing_sets=self.recipe_ing_sets,
            recipe_cost_maps=self.recipe_cost_maps,
            bm25_scores=bm25_scores,
            tfidf_scores=tfidf_scores,
            svd_scores=svd_scores,
        )

        scores = self.ranker.predict(feat_df[self.feature_cols])
        feat_df["rank_score"] = scores

        # Prioritaskan yang benar-benar <= budget dulu, baru urutkan berdasarkan skor LightGBM
        feat_df["fits_budget"] = (feat_df["estimasi_belanja"] <= budget).astype(int)
        feat_df = feat_df.sort_values(
            by=["fits_budget", "rank_score"],
            ascending=[False, False],
        )

        # Hindari judul resep kembar di hasil teratas
        results = []
        seen_titles = set()
        for _, frow in feat_df.iterrows():
            idx = int(frow["idx"])
            row = self.df.iloc[idx]
            title_key = str(row["title"]).strip().lower()
            if title_key in seen_titles:
                continue
            seen_titles.add(title_key)

            ing_clean = json.loads(row["ingredients_clean_json"])
            ing_raw = json.loads(row["ingredients_raw_json"])
            cost_map = self.recipe_cost_maps[idx]
            steps = json.loads(row["steps_json"])

            owned = [i for i in ing_clean if i in pantry_set]
            missing = [i for i in ing_clean if i not in pantry_set]
            missing_details = [
                {"name": m, "estimasi_harga": int(cost_map.get(m, 1500))}
                for m in missing
            ]

            match_pct = int(round((len(owned) / max(len(ing_clean), 1)) * 100))

            results.append({
                "recipe_id": int(row["recipe_id"]),
                "title": row["title"],
                "bahan_utama": str(row["bahan_utama"]).split(","),
                "estimasi_harga_total": int(row["estimasi_harga"]),
                "estimasi_belanja": int(frow["estimasi_belanja"]),
                "fits_budget": bool(frow["estimasi_belanja"] <= budget),
                "match_percent": match_pct,
                "owned_ingredients": owned,
                "missing_ingredients": missing_details,
                "ingredients_raw": ing_raw,
                "steps": steps,
                "loves": int(row["loves"]),
                "score": round(float(frow["rank_score"]), 4),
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
