from src.ranking import quality, rating_part, rerank_score, sentiment_part


def test_rating_bayesiano_penaliza_pocas_calificaciones():
    # 5 estrellas con 3 calificaciones vale menos que 4.7 con 3000.
    assert rating_part(5.0, 3) < rating_part(4.7, 3000)


def test_rating_sube_con_las_estrellas():
    assert rating_part(3.5, 1000) < rating_part(4.0, 1000) < rating_part(4.8, 1000)


def test_sin_rating_vale_el_promedio_y_no_cero():
    # Chroma guarda 0 cuando falta el dato: no tiene que castigar al producto.
    assert rating_part(0, 0) == rating_part(4.4, 0)
    assert rating_part(0, 0) > 0
    # Dato inconsistente (calificaciones pero sin estrellas): tampoco cuenta como un 0.
    assert rating_part(0, 500) == rating_part(4.4, 0)


def test_sentimiento_sin_resenas_vale_el_promedio():
    assert sentiment_part(0.5, 0) == sentiment_part(0.0, 0)


def test_sentimiento_con_muchas_resenas_domina_sobre_el_promedio():
    assert sentiment_part(0.5, 200) > sentiment_part(0.1, 200)


def test_calidad_queda_entre_0_y_1():
    for meta in (
        {},
        {"rating_stars": 5, "rating_count": 10**6, "review_sentiment": 1, "review_count": 500},
        {"rating_stars": 1, "rating_count": 10**6, "review_sentiment": -1, "review_count": 500},
    ):
        assert 0.0 <= quality(meta) <= 1.0


def test_mejor_producto_tiene_mas_calidad():
    bueno = {"rating_stars": 4.8, "rating_count": 5000, "review_sentiment": 0.4, "review_count": 10}
    malo = {"rating_stars": 3.2, "rating_count": 5000, "review_sentiment": 0.0, "review_count": 10}
    assert quality(bueno) > quality(malo)


def test_rerank_con_peso_cero_no_cambia_la_similitud():
    assert rerank_score(0.9, {"rating_stars": 4.8, "rating_count": 100}, weight=0) == 0.9


def test_rerank_suma_calidad_a_la_similitud():
    meta = {"rating_stars": 4.8, "rating_count": 5000}
    assert rerank_score(0.9, meta, weight=0.1) > 0.9
