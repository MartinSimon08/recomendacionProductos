import chromadb
from fastapi import FastAPI, HTTPException, Query

CHROMA_PATH = "data/chroma"
COLLECTION_NAME = "products"
# Umbral inicial: ajustar según los valores reales de similarity en las pruebas.
DEFAULT_MIN_SIMILARITY = 0.5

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
):
    collection = get_collection()

    found = collection.get(ids=[asin], include=["embeddings", "documents", "metadatas"])
    if len(found["ids"]) == 0:
        raise HTTPException(status_code=404, detail=f"asin '{asin}' no encontrado")

    # Pedimos de más: el propio producto y las variantes (mismo título, otro
    # color/talla) se descartan después y no deben dejar la lista corta.
    n_candidates = min(k * 4 + 1, collection.count())
    results = collection.query(
        query_embeddings=[found["embeddings"][0]],
        n_results=n_candidates,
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
        seen_titles.add(title_key)
        recommendations.append(format_product(r_id, doc, meta, similarity=similarity))
        if len(recommendations) == k:
            break

    return {
        "product": format_product(asin, found["documents"][0], found["metadatas"][0]),
        "recommendations": recommendations,
    }
