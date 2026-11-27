import re
import sys

import chromadb
import pandas as pd
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer

INPUT_PATH = "data/products_clean.csv"
CHROMA_PATH = "data/chroma"
DEFAULT_MODEL = "e5"
# Cada modelo tiene su propia colección: los vectores de modelos distintos no son
# comparables entre sí, y así los índices conviven.
# Los modelos e5 exigen prefijos: "passage: " en los documentos y "query: " en las consultas.
# min_similarity_*: pisos por defecto de /search y /recommend. La escala de similitud
# cambia con cada modelo (si se agrega otro, hay que calibrarlo). Son pisos suaves (conservan ~98% de los resultados correctos de
# la evaluación): umbrales más altos dejan listas vacías en consultas difíciles (ej. el
# Dickies 874, o búsquedas en español, que puntúan más bajo).
MODELS = {
    "e5": {
        "name": "intfloat/multilingual-e5-small",
        "collection": "products_e5",
        "doc_prefix": "passage: ",
        "query_prefix": "query: ",
        "min_similarity_search": 0.82,
        "min_similarity_recommend": 0.86,
    },
}

STRING_METADATA = [
    "asin",
    "all_images",
    "product_url",
    "availability",
    "top_review_title",
    "top_review",
    "critical_review_title",
    "critical_review",
]
NUMERIC_METADATA = [
    "price_value",
    "rating_stars",
    "rating_count",
    "review_count",
    "review_positive",
    "review_sentiment",
]


def extract_number(value) -> float:
    # rating_stars viene como "4.6 out of 5 stars" y rating_count como "1,654 ratings".
    if not isinstance(value, str):
        return pd.to_numeric(value, errors="coerce")
    match = re.search(r"\d[\d,]*\.?\d*", value)
    return float(match.group().replace(",", "")) if match else float("nan")


def build_metadata(df: pd.DataFrame) -> list[dict]:
    # Chroma solo acepta str/int/float/bool y rechaza NaN: los rellenamos.
    # Un products_clean.csv viejo, sin columnas de reseñas, se completa con vacíos.
    meta = df.reindex(columns=STRING_METADATA + NUMERIC_METADATA).copy()
    for col in STRING_METADATA:
        meta[col] = meta[col].fillna("").astype(str)
    for col in NUMERIC_METADATA:
        meta[col] = meta[col].apply(extract_number).fillna(0.0).astype(float)
    meta["price_value"] = meta["price_value"].round(2)
    meta["rating_count"] = meta["rating_count"].astype(int)
    meta["review_count"] = meta["review_count"].astype(int)
    for col in ("review_positive", "review_sentiment"):
        meta[col] = meta[col].round(3)

    # breadcrumbs: "Clothing, Shoes & Jewelry › Men › Clothing › ... › Polos"
    # department = 2º nivel (Men/Women/Boys...). Las rutas completas se guardan
    # para comparar categorías en la API (las hojas solas son inconsistentes).
    meta["breadcrumbs"] = df["breadcrumbs"].fillna("").astype(str).values
    meta["department"] = meta["breadcrumbs"].apply(
        lambda b: (parts[1] if len(parts := [p.strip() for p in b.split("›")]) > 1 else "")
    )
    return meta.to_dict(orient="records")


def load_model(model_key: str) -> SentenceTransformer:
    model = SentenceTransformer(MODELS[model_key]["name"])
    # Se limita el largo del texto a 256 tokens.
    model.max_seq_length = 256
    return model


def main(model_key: str = DEFAULT_MODEL):
    if model_key not in MODELS:
        raise SystemExit(f"Modelo desconocido '{model_key}'. Opciones: {', '.join(MODELS)}")
    collection_name = MODELS[model_key]["collection"]

    df = pd.read_csv(INPUT_PATH)
    print(f"{len(df)} productos leídos de {INPUT_PATH}")

    print(f"Cargando modelo {MODELS[model_key]['name']}...")
    model = load_model(model_key)

    print("Generando embeddings...")
    doc_prefix = MODELS[model_key].get("doc_prefix", "")
    embeddings = model.encode(
        [doc_prefix + text for text in df["text_for_embedding"]],
        batch_size=32,
        normalize_embeddings=True,
        show_progress_bar=True,
    )

    client = chromadb.PersistentClient(
        path=CHROMA_PATH, settings=Settings(anonymized_telemetry=False)
    )
    # Recreamos la colección para poder re-ejecutar sin duplicados.
    try:
        client.delete_collection(collection_name)
    except Exception:
        pass
    collection = client.create_collection(
        name=collection_name, metadata={"hnsw:space": "cosine"}
    )

    collection.add(
        ids=df["asin"].astype(str).tolist(),
        embeddings=embeddings.tolist(),
        documents=df["title"].fillna("").tolist(),
        metadatas=build_metadata(df),
    )
    print(f"{collection.count()} productos guardados en {CHROMA_PATH} ({collection_name})")


if __name__ == "__main__":
    # Uso: python src/embed.py [e5]
    main(sys.argv[1] if len(sys.argv) > 1 else DEFAULT_MODEL)
