import os
from functools import lru_cache
from typing import Literal

import chromadb
from chromadb.config import Settings
from fastapi import FastAPI, HTTPException, Query
from sentence_transformers import SentenceTransformer

from src.embed import DEFAULT_MODEL, MODELS, load_model
from src.ranking import DEFAULT_RERANK_WEIGHT, quality, rerank_score

CHROMA_PATH = os.environ.get("CHROMA_PATH", "data/chroma")  # los tests usan otra ruta
ModelKey = Literal["e5"]  # claves de embed.MODELS
RERANK_DESCRIPTION = (
    "Reordena los candidatos sumando un bonus por calidad (rating y reseñas). "
    "Agrega el campo `score`."
)

app = FastAPI(title="Recomendacion de Productos")

client = chromadb.PersistentClient(
    path=CHROMA_PATH, settings=Settings(anonymized_telemetry=False)
)


def get_collection(model: str = DEFAULT_MODEL):
    try:
        return client.get_collection(MODELS[model]["collection"])
    except Exception:
        raise HTTPException(
            status_code=503,
            detail=f"Colección no encontrada. Ejecutá primero: python src/embed.py {model}",
        )


def category_segments(breadcrumbs: str) -> set[str]:
    """Niveles específicos de la ruta, sin raíz, departamento ni "Clothing"."""
    parts = [p.strip() for p in breadcrumbs.split("›") if p.strip()]
    return {p for p in parts[2:] if p != "Clothing"}


@lru_cache(maxsize=len(MODELS))
def get_model(model: str) -> SentenceTransformer:
    # Carga perezosa: solo /search necesita el modelo, /recommend usa vectores guardados.
    return load_model(model)


def collect_results(
    results: dict,
    k: int,
    min_similarity: float,
    exclude_asin: str | None = None,
    exclude_titles: set[str] | None = None,
    required_segments: set[str] | None = None,
    rerank_weight: float | None = None,
) -> list[dict]:
    """Filtra los candidatos de Chroma: umbral, variantes duplicadas y categoría.

    Con `rerank_weight`, entre los candidatos que pasan los filtros se reordena por
    similitud + calidad (ranking.py) y se devuelven los k mejores. Sin él, se devuelven
    los k más parecidos."""
    seen_titles = {t.strip().lower() for t in (exclude_titles or set())}
    collected = []
    for r_id, doc, meta, dist in zip(
        results["ids"][0],
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0],
    ):
        similarity = 1 - dist
        if similarity < min_similarity:
            break  # vienen ordenados por similitud descendente
        title_key = doc.strip().lower()
        if r_id == exclude_asin or title_key in seen_titles:
            continue
        if required_segments and not (
            required_segments & category_segments(meta.get("breadcrumbs", ""))
        ):
            continue
        seen_titles.add(title_key)
        product = format_product(r_id, doc, meta, similarity=similarity)
        if rerank_weight is not None:
            product["score"] = round(rerank_score(similarity, meta, rerank_weight), 4)
        collected.append(product)
        if rerank_weight is None and len(collected) == k:
            break
    if rerank_weight is not None:
        collected.sort(key=lambda p: p["score"], reverse=True)
        collected = collected[:k]
    return collected


def format_product(asin: str, title: str, metadata: dict, similarity: float | None = None) -> dict:
    product = {"asin": asin, "title": title, **metadata, "quality": round(quality(metadata), 3)}
    if similarity is not None:
        product["similarity"] = round(similarity, 4)
    return product


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/recommend/{asin}")
def recommend(
    asin: str,
    k: int = Query(5, ge=1, le=50),
    min_similarity: float | None = Query(
        None, ge=0.0, le=1.0, description="Piso de similitud; por defecto el del modelo"
    ),
    same_category: bool = Query(
        False, description="Solo productos de la misma categoría y departamento"
    ),
    model: ModelKey = Query(DEFAULT_MODEL, description="Modelo de embeddings / índice"),
    rerank: bool = Query(False, description=RERANK_DESCRIPTION),
    rerank_weight: float = Query(DEFAULT_RERANK_WEIGHT, ge=0.0, le=1.0),
):
    collection = get_collection(model)
    if min_similarity is None:
        min_similarity = MODELS[model].get("min_similarity_recommend", 0.0)

    found = collection.get(ids=[asin], include=["embeddings", "documents", "metadatas"])
    if len(found["ids"]) == 0:
        raise HTTPException(status_code=404, detail=f"asin '{asin}' no encontrado")

    # Pedimos de más: el propio producto y las variantes (mismo título, otro
    # color/talla) se descartan después y no deben dejar la lista corta.
    # same_category: mismo departamento (filtro en Chroma) y al menos un nivel
    # de categoría en común (filtro acá). Sin breadcrumbs no se filtra.
    where = None
    query_segments: set[str] = set()
    if same_category:
        query_meta = found["metadatas"][0]
        query_segments = category_segments(query_meta.get("breadcrumbs", ""))
        if query_segments and query_meta.get("department"):
            where = {"department": query_meta["department"]}
        else:
            query_segments = set()

    n_candidates = min(k * (10 if query_segments else 4) + 1, collection.count())
    results = collection.query(
        query_embeddings=[found["embeddings"][0]],
        n_results=n_candidates,
        where=where,
        include=["documents", "metadatas", "distances"],
    )

    recommendations = collect_results(
        results,
        k=k,
        min_similarity=min_similarity,
        exclude_asin=asin,
        exclude_titles={found["documents"][0]},
        required_segments=query_segments,
        rerank_weight=rerank_weight if rerank else None,
    )

    return {
        "product": format_product(asin, found["documents"][0], found["metadatas"][0]),
        "recommendations": recommendations,
    }


@app.get("/search")
def search(
    q: str = Query(..., min_length=2, description="Texto libre en inglés, ej: running shoes"),
    k: int = Query(5, ge=1, le=50),
    # Consulta corta vs. texto largo: la escala es distinta a la de /recommend.
    min_similarity: float | None = Query(
        None, ge=0.0, le=1.0, description="Piso de similitud; por defecto el del modelo"
    ),
    model: ModelKey = Query(DEFAULT_MODEL, description="Modelo de embeddings / índice"),
    rerank: bool = Query(False, description=RERANK_DESCRIPTION),
    rerank_weight: float = Query(DEFAULT_RERANK_WEIGHT, ge=0.0, le=1.0),
):
    collection = get_collection(model)
    if min_similarity is None:
        min_similarity = MODELS[model].get("min_similarity_search", 0.0)
    query_prefix = MODELS[model].get("query_prefix", "")
    query_embedding = get_model(model).encode(
        [query_prefix + q], normalize_embeddings=True
    )

    results = collection.query(
        query_embeddings=query_embedding.tolist(),
        n_results=min(k * 4, collection.count()),
        include=["documents", "metadatas", "distances"],
    )
    return {
        "query": q,
        "results": collect_results(
            results,
            k=k,
            min_similarity=min_similarity,
            rerank_weight=rerank_weight if rerank else None,
        ),
    }
