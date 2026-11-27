import math

import pandas as pd
import pytest

pytest.importorskip("chromadb")

from src import embed  # noqa: E402


def test_extract_number_de_las_estrellas():
    assert embed.extract_number("4.6 out of 5 stars") == 4.6


def test_extract_number_de_la_cantidad_con_comas():
    assert embed.extract_number("1,654 ratings") == 1654.0


def test_extract_number_sin_numero_es_nan():
    assert math.isnan(embed.extract_number("sin datos"))


def test_extract_number_deja_pasar_numeros():
    assert embed.extract_number(4.5) == 4.5


def make_df(**overrides):
    row = {
        "asin": "A1",
        "all_images": "['http://img/1.jpg']",
        "product_url": "http://amazon/A1",
        "availability": "In Stock",
        "price_value": 19.9926,
        "rating_stars": "4.6 out of 5 stars",
        "rating_count": "1,654 ratings",
        "breadcrumbs": "Clothing, Shoes & Jewelry › Men › Clothing › Jeans",
        "review_count": 10,
        "review_positive": 0.7,
        "review_sentiment": 0.18616,
        "top_review_title": "Great",
        "top_review": "Really great pants, I would buy again.",
        "critical_review_title": "",
        "critical_review": "",
    }
    return pd.DataFrame([{**row, **overrides}])


def test_metadata_parsea_ratings_y_redondea_precio():
    meta = embed.build_metadata(make_df())[0]
    assert meta["rating_stars"] == 4.6
    assert meta["rating_count"] == 1654
    assert isinstance(meta["rating_count"], int)
    assert meta["price_value"] == 19.99


def test_metadata_saca_el_departamento_de_los_breadcrumbs():
    assert embed.build_metadata(make_df())[0]["department"] == "Men"
    assert embed.build_metadata(make_df(breadcrumbs=float("nan")))[0]["department"] == ""


def test_metadata_incluye_los_datos_de_resenas():
    meta = embed.build_metadata(make_df())[0]
    assert meta["review_count"] == 10
    assert meta["review_sentiment"] == 0.186
    assert meta["top_review"].startswith("Really great")


def test_metadata_no_tiene_nan_ni_tipos_que_chroma_rechace():
    # Chroma solo acepta str/int/float/bool y falla con NaN.
    df = make_df(price_value=float("nan"), rating_stars=float("nan"), rating_count=float("nan"),
                 availability=float("nan"))
    for value in embed.build_metadata(df)[0].values():
        assert isinstance(value, (str, int, float))
        assert not (isinstance(value, float) and math.isnan(value))


def test_metadata_sin_columnas_de_resenas_las_completa_con_vacios():
    df = make_df().drop(columns=[c for c in make_df().columns if "review" in c])
    meta = embed.build_metadata(df)[0]
    assert meta["review_count"] == 0
    assert meta["top_review"] == ""
