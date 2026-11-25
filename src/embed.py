import re

import chromadb
import pandas as pd
from sentence_transformers import SentenceTransformer

INPUT_PATH = "data/products_clean.csv"
CHROMA_PATH = "data/chroma"
COLLECTION_NAME = "products"
MODEL_NAME = "all-MiniLM-L6-v2"

STRING_METADATA = ["asin", "all_images", "product_url", "availability"]
NUMERIC_METADATA = ["price_value", "rating_stars", "rating_count"]


def extract_number(value) -> float:
    # rating_stars viene como "4.6 out of 5 stars" y rating_count como "1,654 ratings".
    if not isinstance(value, str):
        return pd.to_numeric(value, errors="coerce")
    match = re.search(r"\d[\d,]*\.?\d*", value)
    return float(match.group().replace(",", "")) if match else float("nan")


def build_metadata(df: pd.DataFrame) -> list[dict]:
    # Chroma solo acepta str/int/float/bool y rechaza NaN: los rellenamos.
    meta = df[STRING_METADATA + NUMERIC_METADATA].copy()
    for col in STRING_METADATA:
        meta[col] = meta[col].fillna("").astype(str)
    for col in NUMERIC_METADATA:
        meta[col] = meta[col].apply(extract_number).fillna(0.0).astype(float)
    meta["price_value"] = meta["price_value"].round(2)
    meta["rating_count"] = meta["rating_count"].astype(int)

    # breadcrumbs: "Clothing, Shoes & Jewelry › Men › Clothing › ... › Polos"
    # department = 2º nivel (Men/Women/Boys...). Las rutas completas se guardan
    # para comparar categorías en la API (las hojas solas son inconsistentes).
    meta["breadcrumbs"] = df["breadcrumbs"].fillna("").astype(str).values
    meta["department"] = meta["breadcrumbs"].apply(
        lambda b: (parts[1] if len(parts := [p.strip() for p in b.split("›")]) > 1 else "")
    )
    return meta.to_dict(orient="records")


def main():
    df = pd.read_csv(INPUT_PATH)
    print(f"{len(df)} productos leídos de {INPUT_PATH}")

    print(f"Cargando modelo {MODEL_NAME}...")
    model = SentenceTransformer(MODEL_NAME)

    print("Generando embeddings...")
    embeddings = model.encode(
        df["text_for_embedding"].tolist(),
        batch_size=32,
        normalize_embeddings=True,
        show_progress_bar=True,
    )

    client = chromadb.PersistentClient(path=CHROMA_PATH)
    # Recreamos la colección para poder re-ejecutar sin duplicados.
    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass
    collection = client.create_collection(
        name=COLLECTION_NAME, metadata={"hnsw:space": "cosine"}
    )

    collection.add(
        ids=df["asin"].astype(str).tolist(),
        embeddings=embeddings.tolist(),
        documents=df["title"].fillna("").tolist(),
        metadatas=build_metadata(df),
    )
    print(f"{collection.count()} productos guardados en {CHROMA_PATH}")


if __name__ == "__main__":
    main()
