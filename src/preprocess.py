import re

import pandas as pd

INPUT_PATH = "amazon/products.csv"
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

# about_item y product_description vienen de listas de bullets scrapeadas
# sin separador entre uno y otro (ej. "...casual dayEffortless Style:...").
BULLET_COLUMNS = {"about_item", "product_description"}


def clean_text(value: str, split_glued_words: bool = False) -> str:
    if not isinstance(value, str):
        return ""
    if split_glued_words:
        value = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", value)
    value = re.sub(r"\s+", " ", value)
    return value.strip()


def build_combined_text(row: pd.Series) -> str:
    parts = [clean_text(row[col]) for col in TEXT_COLUMNS]
    return " ".join(part for part in parts if part)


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

    df.to_csv(OUTPUT_PATH, index=False)
    print(f"{len(df)} productos limpios guardados en {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
