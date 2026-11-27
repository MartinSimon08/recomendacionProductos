import pandas as pd
import pytest

from src import preprocess


def make_reviews(rows):
    base = {
        "productASIN": "A1",
        "rating": 5,
        "sentiment_score": 0.3,
        "helpfulVoteCount": 0,
        "verifiedPurchase": "TRUE",
        "reviewTitle": "Title",
        "reviewText": "x" * 60,
    }
    return pd.DataFrame([{**base, **row} for row in rows])


def test_shorten_no_toca_textos_cortos():
    assert preprocess.shorten("hello world", 50) == "hello world"


def test_shorten_corta_en_una_palabra_entera_y_agrega_puntos():
    out = preprocess.shorten("one two three four five six", 15)
    assert out == "one two three…"
    assert len(out) <= 16


def test_clean_text_junta_espacios_y_tolera_nan():
    assert preprocess.clean_text("  a \n  b\t c ") == "a b c"
    assert preprocess.clean_text(float("nan")) == ""


def test_resumen_cuenta_resenas_y_promedia_sentimiento():
    df = make_reviews(
        [
            {"rating": 5, "sentiment_score": 0.4},
            {"rating": 4, "sentiment_score": 0.2},
            {"rating": 1, "sentiment_score": 0.0},
            {"rating": 2, "sentiment_score": 0.0},
        ]
    )
    row = preprocess.summarize_reviews(df).iloc[0]
    assert row["review_count"] == 4
    assert row["review_positive"] == pytest.approx(0.5)  # 4 y 5 estrellas
    assert row["review_sentiment"] == pytest.approx(0.15)


def test_resena_destacada_es_la_positiva_con_mas_votos_utiles():
    df = make_reviews(
        [
            {"rating": 5, "helpfulVoteCount": 2, "reviewTitle": "poco util", "reviewText": "a" * 50},
            {"rating": 5, "helpfulVoteCount": 40, "reviewTitle": "muy util", "reviewText": "b" * 50},
            {"rating": 1, "helpfulVoteCount": 99, "reviewTitle": "critica", "reviewText": "c" * 50},
        ]
    )
    row = preprocess.summarize_reviews(df).iloc[0]
    assert row["top_review_title"] == "muy util"
    assert row["critical_review_title"] == "critica"


def test_ignora_resenas_demasiado_cortas_para_mostrar():
    df = make_reviews([{"rating": 5, "reviewText": "great"}])
    row = preprocess.summarize_reviews(df).iloc[0]
    assert row["review_count"] == 1  # cuenta para las estadísticas
    assert row["top_review"] == ""  # pero no se muestra


def test_producto_sin_criticas_deja_la_critica_vacia():
    df = make_reviews([{"rating": 5}, {"rating": 4}])
    row = preprocess.summarize_reviews(df).iloc[0]
    assert row["critical_review"] == ""


def test_texto_de_resena_largo_se_recorta():
    df = make_reviews([{"reviewText": "word " * 200}])
    row = preprocess.summarize_reviews(df).iloc[0]
    assert len(row["top_review"]) <= preprocess.MAX_REVIEW_CHARS + 1


def test_add_reviews_deja_en_cero_los_productos_sin_resenas(tmp_path):
    reviews = make_reviews([{"productASIN": "A1"}])
    path = tmp_path / "reviews.csv"
    reviews.to_csv(path, index=False)
    products = pd.DataFrame({"asin": ["A1", "B2"]})

    out = preprocess.add_reviews(products, str(path)).set_index("asin")

    assert out.loc["A1", "review_count"] == 1
    assert out.loc["B2", "review_count"] == 0
    assert out.loc["B2", "top_review"] == ""
    assert not out.isna().any().any()


def test_add_reviews_sin_archivo_no_falla(tmp_path):
    out = preprocess.add_reviews(pd.DataFrame({"asin": ["A1"]}), str(tmp_path / "no-existe.csv"))
    assert out.loc[0, "review_count"] == 0
    assert out.loc[0, "critical_review"] == ""
