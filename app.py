import json
import os
from typing import List

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.vercel_recommender import LightRecipeRecommender

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
META_PATH = os.path.join(BASE_DIR, "models", "vercel_meta.json.gz")
ARRAYS_PATH = os.path.join(BASE_DIR, "models", "vercel_arrays.npz")
OPTIONS_PATH = os.path.join(BASE_DIR, "data", "pantry_options.json")
STATIC_DIR = os.path.join(BASE_DIR, "static")

app = FastAPI(title="MasakHemat AI - Rekomendasi Resep")

recommender = LightRecipeRecommender(META_PATH, ARRAYS_PATH)
with open(OPTIONS_PATH, encoding="utf-8") as fh:
    PANTRY_OPTIONS = json.load(fh)

if os.path.isdir(STATIC_DIR):
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


class RecommendRequest(BaseModel):
    budget: int = Field(default=15000, ge=1000, le=500000)
    bahan_utama: str = Field(default="tempe")
    pantry_ingredients: List[str] = Field(default_factory=list)
    top_k: int = Field(default=8, ge=1, le=20)


@app.get("/")
def serve_home():
    return FileResponse(os.path.join(STATIC_DIR, "index.html"))


@app.get("/health")
def health():
    return {"status": "ok", "total_recipes": recommender.n_docs}


@app.get("/api/options")
def get_options():
    return {
        "bahan_utama": ["ayam", "tahu", "tempe", "sayur", "telur"],
        "pantry_options": PANTRY_OPTIONS,
    }


@app.post("/api/recommend")
def recommend_recipes(req: RecommendRequest):
    try:
        return recommender.recommend(
            budget=req.budget,
            bahan_utama=req.bahan_utama,
            pantry_ingredients=req.pantry_ingredients,
            top_k=req.top_k,
        )
    except ValueError as err:
        raise HTTPException(status_code=400, detail=str(err))
