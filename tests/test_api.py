"""Tests de la API contra un índice de juguete: vectores 2D armados a mano.

Cada producto es un ángulo; la similitud coseno entre dos productos es el coseno de la
diferencia de ángulos. Así el orden esperado se puede calcular a ojo y no hace falta el
modelo real ni el índice real.
"""
import math

import numpy as np
import pytest

pytest.importorskip("chromadb")
pytest.importorskip("fastapi")
pytest.importorskip("httpx")

import chromadb  # noqa: E402
from chromadb.config import Settings  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from src import api as api_module  # noqa: E402

POLOS = "Clothing, Shoes & Jewelry › Men › Clothing › Shirts › Polos"
JEANS = "Clothing, Shoes & Jewelry › Men › Clothing › Jeans"
BOYS = "Clothing, Shoes & Jewelry › Boys › Clothing › Shirts › Polos"


def vec(degrees):
    r = math.radians(degrees)
    return [math.cos(r), math.sin(r)]


def product(asin, title, deg, breadcrumbs=POLOS, **meta):
    department = breadcrumbs.split("›")[1].strip()
    base = {
        "breadcrumbs": breadcrumbs,
        "department": department,
        "rating_stars": 4.4,
        "rating_count": 1000,
        "review_count": 10,
        "review_sentiment": 0.3,
        "top_review": "A very useful review about this product.",
        "price_value": 19.99,
    }
    return {"asin": asin, "title": title, "deg": deg, "meta": {**base, **meta}}


# Similitud contra P1 (ángulo 0): P6 .996, P2/P3 .985, P8 .978, P7 .970, P4 .906, P5 .174
CATALOG = [
    product("P1", "Alpha Polo Shirt", 0),
    product("P2", "Beta Polo Shirt", 10, rating_stars=4.0, rating_count=50, review_sentiment=0.1),
    product("P3", "Beta Polo Shirt", 10),  # variante de P2: mismo título
    product("P4", "Gamma Golf Polo", 25),
    product("P5", "Delta Jeans", 80, breadcrumbs=JEANS),
    product("P6", "Boys Polo", 5, breadcrumbs=BOYS, rating_stars=3.0, rating_count=100, review_sentiment=0.0),
    product("P7", "Epsilon Polo", 14, rating_stars=4.8, rating_count=5000, review_sentiment=0.4),
    product("P8", "Zeta Polo", 12, rating_stars=0, rating_count=0, review_count=0, review_sentiment=0.0),
]
TITLES = {p["asin"]: p["title"] for p in CATALOG}


class FakeModel:
    """Reemplaza al modelo real: cada consulta conocida tiene un ángulo."""

    ANGLES = {"query: polo": 0, "query: jeans": 80, "query: gpu": 170}

    def encode(self, texts, normalize_embeddings=True):
        return np.array([vec(self.ANGLES.get(t, 135)) for t in texts])


def make_chroma(path):
    return chromadb.PersistentClient(path=str(path), settings=Settings(anonymized_telemetry=False))


@pytest.fixture
def client(tmp_path, monkeypatch):
    chroma = make_chroma(tmp_path / "chroma")
    collection = chroma.create_collection("products_e5", metadata={"hnsw:space": "cosine"})
    collection.add(
        ids=[p["asin"] for p in CATALOG],
        embeddings=[vec(p["deg"]) for p in CATALOG],
        documents=[p["title"] for p in CATALOG],
        metadatas=[p["meta"] for p in CATALOG],
    )
    monkeypatch.setattr(api_module, "client", chroma)
    monkeypatch.setattr(api_module, "get_model", lambda model: FakeModel())
    return TestClient(api_module.app)


@pytest.fixture
def client_sin_indice(tmp_path, monkeypatch):
    monkeypatch.setattr(api_module, "client", make_chroma(tmp_path / "vacio"))
    return TestClient(api_module.app)


def titles(items):
    return [i["title"] for i in items]


# --- /health ------------------------------------------------------------------------
def test_health(client):
    assert client.get("/health").json() == {"status": "ok"}


# --- /recommend ---------------------------------------------------------------------
def test_recommend_producto_inexistente_da_404(client):
    response = client.get("/recommend/NO-EXISTE")
    assert response.status_code == 404
    assert "NO-EXISTE" in response.json()["detail"]


def test_recommend_devuelve_el_producto_consultado(client):
    body = client.get("/recommend/P1").json()
    assert body["product"]["asin"] == "P1"
    assert body["product"]["title"] == "Alpha Polo Shirt"


def test_recommend_ordena_por_similitud_y_no_incluye_al_propio_producto(client):
    items = client.get("/recommend/P1?k=10").json()["recommendations"]
    assert "P1" not in [i["asin"] for i in items]
    similarities = [i["similarity"] for i in items]
    assert similarities == sorted(similarities, reverse=True)
    assert similarities[0] == pytest.approx(math.cos(math.radians(5)), abs=1e-3)


def test_recommend_respeta_k(client):
    assert len(client.get("/recommend/P1?k=2").json()["recommendations"]) == 2


def test_recommend_no_repite_variantes_del_mismo_titulo(client):
    items = client.get("/recommend/P1?k=10").json()["recommendations"]
    assert titles(items).count("Beta Polo Shirt") == 1


def test_recommend_descarta_variantes_del_propio_producto(client):
    # P3 es variante de P2: al consultar P2 no tiene que recomendarse a sí mismo con otro id.
    items = client.get("/recommend/P2?k=10&min_similarity=0").json()["recommendations"]
    assert "Beta Polo Shirt" not in titles(items)


def test_recommend_piso_de_similitud_por_defecto_corta_lo_lejano(client):
    asins = [i["asin"] for i in client.get("/recommend/P1?k=10").json()["recommendations"]]
    assert "P5" not in asins  # jeans, similitud ~0.17


def test_recommend_min_similarity_explicito(client):
    items = client.get("/recommend/P1?k=10&min_similarity=0.99").json()["recommendations"]
    assert [i["asin"] for i in items] == ["P6"]


def test_recommend_min_similarity_cero_deja_pasar_todo(client):
    asins = [i["asin"] for i in client.get("/recommend/P1?k=10&min_similarity=0").json()["recommendations"]]
    assert "P5" in asins


def test_recommend_same_category_excluye_otro_departamento_y_otra_categoria(client):
    url = "/recommend/P1?k=10&min_similarity=0&same_category=true"
    asins = [i["asin"] for i in client.get(url).json()["recommendations"]]
    assert "P6" not in asins  # Boys: otro departamento
    assert "P5" not in asins  # Jeans: ninguna categoría en común
    assert "P4" in asins  # Polos de hombre


def test_recommend_sin_same_category_si_aparece_el_de_otro_departamento(client):
    asins = [i["asin"] for i in client.get("/recommend/P1?k=10").json()["recommendations"]]
    assert "P6" in asins


@pytest.mark.parametrize("k", [0, 51, -1])
def test_recommend_k_fuera_de_rango_da_422(client, k):
    assert client.get(f"/recommend/P1?k={k}").status_code == 422


def test_recommend_sin_indice_da_503(client_sin_indice):
    response = client_sin_indice.get("/recommend/P1")
    assert response.status_code == 503
    assert "embed.py" in response.json()["detail"]


def test_recommend_modelo_desconocido_da_422(client):
    assert client.get("/recommend/P1?model=otro").status_code == 422


# --- calidad y reseñas ----------------------------------------------------------------
def test_cada_producto_trae_calidad_entre_0_y_1(client):
    body = client.get("/recommend/P1?k=10&min_similarity=0").json()
    for item in [body["product"], *body["recommendations"]]:
        assert 0.0 <= item["quality"] <= 1.0


def test_los_datos_de_resenas_llegan_en_la_respuesta(client):
    product = client.get("/recommend/P1").json()["product"]
    assert product["review_count"] == 10
    assert product["top_review"].startswith("A very useful")


def test_sin_rerank_no_hay_campo_score(client):
    items = client.get("/recommend/P1?k=3").json()["recommendations"]
    assert all("score" not in i for i in items)


def test_rerank_con_peso_cero_mantiene_el_orden(client):
    base = client.get("/recommend/P1?k=10").json()["recommendations"]
    reranked = client.get("/recommend/P1?k=10&rerank=true&rerank_weight=0").json()["recommendations"]
    assert [i["asin"] for i in reranked] == [i["asin"] for i in base]


def test_rerank_sube_al_de_mejor_calidad_y_baja_al_peor(client):
    items = client.get("/recommend/P1?k=10&rerank=true&rerank_weight=1").json()["recommendations"]
    assert items[0]["title"] == "Epsilon Polo"  # 4.8 estrellas con 5000 calificaciones
    assert items[-1]["title"] == "Boys Polo"  # el más parecido, pero 3.0 estrellas
    assert all("score" in i for i in items)
    scores = [i["score"] for i in items]
    assert scores == sorted(scores, reverse=True)


def test_rerank_no_cambia_la_similitud_reportada(client):
    base = {i["asin"]: i["similarity"] for i in client.get("/recommend/P1?k=10").json()["recommendations"]}
    for item in client.get("/recommend/P1?k=10&rerank=true&rerank_weight=1").json()["recommendations"]:
        assert item["similarity"] == base[item["asin"]]


def test_rerank_respeta_k(client):
    assert len(client.get("/recommend/P1?k=2&rerank=true").json()["recommendations"]) == 2


# --- /search --------------------------------------------------------------------------
def test_search_devuelve_la_consulta_y_ordena_por_similitud(client):
    body = client.get("/search?q=polo&k=10").json()
    assert body["query"] == "polo"
    similarities = [r["similarity"] for r in body["results"]]
    assert similarities == sorted(similarities, reverse=True)
    assert body["results"][0]["title"] == "Alpha Polo Shirt"
    assert similarities[0] == pytest.approx(1.0, abs=1e-3)


def test_search_respeta_k_y_no_repite_variantes(client):
    assert len(client.get("/search?q=polo&k=3").json()["results"]) == 3
    assert titles(client.get("/search?q=polo&k=10").json()["results"]).count("Beta Polo Shirt") == 1


def test_search_no_devuelve_lo_que_no_supera_el_piso(client):
    # "jeans" solo se parece a los jeans: lo demás queda por debajo del piso.
    body = client.get("/search?q=jeans&k=10").json()
    assert titles(body["results"]) == ["Delta Jeans"]


def test_search_de_algo_que_no_hay_devuelve_lista_vacia(client):
    assert client.get("/search?q=gpu").json()["results"] == []


def test_search_con_piso_cero_deja_pasar_lo_que_el_piso_por_defecto_corta(client):
    por_defecto = client.get("/search?q=jeans&k=10").json()["results"]
    sin_piso = client.get("/search?q=jeans&k=10&min_similarity=0").json()["results"]
    assert len(sin_piso) > len(por_defecto)


def test_search_consulta_muy_corta_da_422(client):
    assert client.get("/search?q=a").status_code == 422


def test_search_sin_consulta_da_422(client):
    assert client.get("/search").status_code == 422


def test_search_con_rerank_agrega_score(client):
    results = client.get("/search?q=polo&k=5&rerank=true&rerank_weight=1").json()["results"]
    assert all("score" in r for r in results)
    assert results[0]["title"] == "Epsilon Polo"


def test_search_sin_indice_da_503(client_sin_indice, monkeypatch):
    monkeypatch.setattr(api_module, "get_model", lambda model: FakeModel())
    assert client_sin_indice.get("/search?q=polo").status_code == 503


# --- funciones auxiliares -------------------------------------------------------------
def test_category_segments_ignora_raiz_departamento_y_clothing():
    assert api_module.category_segments(POLOS) == {"Shirts", "Polos"}
    assert api_module.category_segments("") == set()
