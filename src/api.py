import chromadb
from fastapi import FastAPI, HTTPException, Query

CHROMA_PATH = "data/chroma"
COLLECTION_NAME = "products"
# Calibrado con polo (0.76-0.89) y pantalón Dickies (0.60-0.70).
DEFAULT_MIN_SIMILARITY = 0.6  # piso de seguridad; el rango varía por categoría

app = FastAPI(title="Recomendacion de Productos")

client = chromadb.PersistentClient(path=CHROMA_PATH)


def get_collection():
    try:
        return client.get_collection(COLLECTION_NAME)
    except Exception:
        raise HTTPException(
            status_code=503,
            detail="Colección no encontrada. Ejecutá primero src/embed.py",
        )


def category_segments(breadcrumbs: str) -> set[str]:
    """Niveles específicos de la ruta, sin raíz, departamento ni "Clothing"."""
    parts = [p.strip() for p in breadcrumbs.split("›") if p.strip()]
    return {p for p in parts[2:] if p != "Clothing"}


def format_product(asin: str, title: str, metadata: dict, similarity: float | None = None) -> dict:
    product = {"asin": asin, "title": title, **metadata}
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
    min_similarity: float = Query(DEFAULT_MIN_SIMILARITY, ge=0.0, le=1.0),
    same_category: bool = Query(
        False, description="Solo productos de la misma categoría y departamento"
    ),
):
    collection = get_collection()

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

    seen_titles = {found["documents"][0].strip().lower()}
    recommendations = []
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
        if r_id == asin or title_key in seen_titles:
            continue
        if query_segments and not (query_segments & category_segments(meta.get("breadcrumbs", ""))):
            continue
        seen_titles.add(title_key)
        recommendations.append(format_product(r_id, doc, meta, similarity=similarity))
        if len(recommendations) == k:
            break

    return {
        "product": format_product(asin, found["documents"][0], found["metadatas"][0]),
        "recommendations": recommendations,
    }
