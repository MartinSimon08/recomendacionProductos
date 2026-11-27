import os
import re

import pandas as pd

INPUT_PATH = "amazon/products.csv"
REVIEWS_PATH = "amazon/reviews.csv"
OUTPUT_PATH = "data/products_clean.csv"

TEXT_COLUMNS = [
    "title",
    "brand_name",
    "breadcrumbs",
    "about_item",
    "product_description",
    "customer_review_summary",
]

METADATA_COLUMNS = [
    "asin",
    "price_value",
    "rating_stars",
    "rating_count",
    "all_images",
    "product_url",
    "availability",
]

# Columnas que se agregan a partir de reviews.csv (una fila por producto).
REVIEW_NUMBER_COLUMNS = ["review_count", "review_positive", "review_sentiment"]
REVIEW_TEXT_COLUMNS = [
    "top_review_title",
    "top_review",
    "critical_review_title",
    "critical_review",
]
REVIEW_COLUMNS = REVIEW_NUMBER_COLUMNS + REVIEW_TEXT_COLUMNS

# about_item y product_description vienen de listas de bullets scrapeadas
# sin separador entre uno y otro (ej. "...casual dayEffortless Style:...").
BULLET_COLUMNS = {"about_item", "product_description"}

MIN_REVIEW_CHARS = 40  # reseñas más cortas no sirven para mostrar
MAX_REVIEW_CHARS = 300


def clean_text(value: str, split_glued_words: bool = False) -> str:
    if not isinstance(value, str):
        return ""
    if split_glued_words:
        value = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", value)
    value = re.sub(r"\s+", " ", value)
    return value.strip()


def shorten(text: str, limit: int = MAX_REVIEW_CHARS) -> str:
    """Recorta en el último espacio antes del límite y agrega puntos suspensivos."""
    if len(text) <= limit:
        return text
    cut = text[:limit].rsplit(" ", 1)[0]
    return cut.rstrip(".,;:!?-") + "…"


def build_combined_text(row: pd.Series) -> str:
    parts = [clean_text(row[col]) for col in TEXT_COLUMNS]
    return " ".join(part for part in parts if part)


def pick_review(group: pd.DataFrame, mask: pd.Series) -> tuple[str, str]:
    """Elige la reseña más útil entre las que cumplen `mask` (título, texto)."""
    candidates = group[mask & (group["text"].str.len() >= MIN_REVIEW_CHARS)]
    if candidates.empty:
        return "", ""
    best = candidates.sort_values(
        ["helpful", "verified", "length"], ascending=False
    ).iloc[0]
    return shorten(best["title"], 100), shorten(best["text"])


def summarize_reviews(reviews: pd.DataFrame) -> pd.DataFrame:
    """Resume reviews.csv en una fila por producto.

    - review_count: cantidad de reseñas disponibles (es una muestra, no el total).
    - review_positive: proporción con 4 o 5 estrellas.
    - review_sentiment: promedio de sentiment_score.
    - top_review: la reseña positiva (4-5 estrellas) con más votos de utilidad.
    - critical_review: la reseña crítica (1-3 estrellas) con más votos de utilidad.
    """
    df = pd.DataFrame(
        {
            "asin": reviews["productASIN"].astype(str),
            "rating": pd.to_numeric(reviews["rating"], errors="coerce"),
            "sentiment": pd.to_numeric(reviews["sentiment_score"], errors="coerce"),
            "helpful": pd.to_numeric(reviews["helpfulVoteCount"], errors="coerce").fillna(0),
            "verified": reviews["verifiedPurchase"].astype(str).str.lower().eq("true"),
            "title": reviews["reviewTitle"].apply(clean_text),
            "text": reviews["reviewText"].apply(clean_text),
        }
    )
    df["length"] = df["text"].str.len()

    rows = []
    for asin, group in df.groupby("asin"):
        rated = group["rating"].dropna()
        top_title, top_text = pick_review(group, group["rating"] >= 4)
        crit_title, crit_text = pick_review(group, group["rating"] <= 3)
        rows.append(
            {
                "asin": asin,
                "review_count": len(group),
                "review_positive": float((rated >= 4).mean()) if len(rated) else 0.0,
                "review_sentiment": float(group["sentiment"].mean())
                if group["sentiment"].notna().any()
                else 0.0,
                "top_review_title": top_title,
                "top_review": top_text,
                "critical_review_title": crit_title,
                "critical_review": crit_text,
            }
        )
    return pd.DataFrame(rows, columns=["asin"] + REVIEW_COLUMNS)


def add_reviews(df: pd.DataFrame, reviews_path: str = REVIEWS_PATH) -> pd.DataFrame:
    """Une el resumen de reseñas a los productos. Sin reviews.csv, queda todo vacío."""
    if os.path.exists(reviews_path):
        summary = summarize_reviews(pd.read_csv(reviews_path))
        df = df.merge(summary, on="asin", how="left")
    else:
        print(f"No se encontró {reviews_path}: el catálogo queda sin datos de reseñas.")
        for col in REVIEW_COLUMNS:
            df[col] = pd.NA

    for col in REVIEW_TEXT_COLUMNS:
        df[col] = df[col].fillna("")
    for col in REVIEW_NUMBER_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)
    df["review_count"] = df["review_count"].astype(int)
    return df


def main():
    df = pd.read_csv(INPUT_PATH)

    df = df[TEXT_COLUMNS + METADATA_COLUMNS].copy()
    df.drop_duplicates(subset="asin", inplace=True)

    for col in TEXT_COLUMNS:
        df[col] = df[col].apply(clean_text, split_glued_words=col in BULLET_COLUMNS)

    df["text_for_embedding"] = df.apply(build_combined_text, axis=1)

    has_title = df["title"] != ""
    has_description = (df["about_item"] != "") | (df["product_description"] != "")
    df = df[has_title & has_description]

    df = add_reviews(df)

    df.to_csv(OUTPUT_PATH, index=False)
    with_reviews = int((df["review_count"] > 0).sum())
    print(f"{len(df)} productos limpios guardados en {OUTPUT_PATH} ({with_reviews} con reseñas)")


if __name__ == "__main__":
    main()
