"""Interfaz web del motor de recomendación. Consume la API (no toca Chroma directo)."""

import ast
import os
import struct
import zlib

import requests
import streamlit as st

API_URL = os.environ.get("API_URL", "http://localhost:8000")
COLUMNS = 4

def blank_icon() -> bytes:
    """PNG transparente de 16x16: Streamlit pone su logo si no se define page_icon."""
    size = 16

    def chunk(kind: bytes, data: bytes) -> bytes:
        body = kind + data
        return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body))

    rows = b"".join(b"\x00" + b"\x00\x00\x00\x00" * size for _ in range(size))
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", size, size, 8, 6, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(rows))
        + chunk(b"IEND", b"")
    )


st.set_page_config(page_title="Recomendación de productos", page_icon=blank_icon(), layout="wide")


def call_api(path: str, **params):
    """GET a la API. Devuelve el JSON o None (mostrando el error en pantalla)."""
    try:
        response = requests.get(f"{API_URL}{path}", params=params, timeout=120)
    except requests.RequestException as error:
        st.error(f"No se pudo conectar a la API ({API_URL}): {error}")
        return None
    if response.status_code != 200:
        detail = response.json().get("detail", response.text) if response.content else ""
        st.error(f"La API respondió {response.status_code}: {detail}")
        return None
    return response.json()


def first_image(product: dict) -> str | None:
    try:
        images = ast.literal_eval(product.get("all_images", "[]"))
    except (ValueError, SyntaxError):
        return None
    return images[0] if images else None


def show_reviews(product: dict):
    """Reseña destacada y reseña crítica (las más útiles según los votos de Amazon)."""
    top, critical = product.get("top_review"), product.get("critical_review")
    if not (top or critical):
        return
    with st.expander("Ver reseñas"):
        if top:
            st.markdown(f"**A favor:** {product.get('top_review_title', '')}")
            st.caption(top)
        if critical:
            st.markdown(f"**En contra:** {product.get('critical_review_title', '')}")
            st.caption(critical)


def show_card(product: dict, key: str, with_button: bool = True):
    image = first_image(product)
    if image:
        st.image(image, use_column_width=True)  # streamlit 1.38 no tiene use_container_width
    st.markdown(f"**{product['title'][:90]}{'…' if len(product['title']) > 90 else ''}**")

    details = []
    if product.get("price_value"):
        details.append(f"💲 {product['price_value']:.2f}")
    if product.get("rating_stars"):
        details.append(f"⭐ {product['rating_stars']} ({product['rating_count']:,})")
    if details:
        st.caption(" · ".join(details))
    if "similarity" in product:
        st.progress(min(max(product["similarity"], 0.0), 1.0), text=f"similitud {product['similarity']:.3f}")
    if product.get("review_count"):
        st.caption(
            f"Reseñas: {product['review_count']} · {product['review_positive']:.0%} positivas"
        )
    st.caption(product.get("breadcrumbs", "").replace("Clothing, Shoes & Jewelry › ", ""))
    st.markdown(f"[Ver en Amazon]({product['product_url']})")
    show_reviews(product)
    if with_button and st.button("Ver similares", key=key):
        st.session_state["asin"] = product["asin"]
        st.rerun()


def show_grid(products: list[dict], prefix: str):
    for start in range(0, len(products), COLUMNS):
        columns = st.columns(COLUMNS)
        for column, product in zip(columns, products[start : start + COLUMNS]):
            with column:
                show_card(product, key=f"{prefix}-{product['asin']}")


# --- Barra lateral ---------------------------------------------------------
with st.sidebar:
    st.header("Ajustes")
    k = st.slider("Cantidad de resultados (k)", 1, 20, 8)
    same_category = st.checkbox(
        "Misma categoría",
        value=True,
        help="En 'Ver similares': solo productos del mismo departamento y categoría.",
    )
    rerank = st.checkbox(
        "Priorizar los mejor valorados",
        help="Reordena los resultados sumando un bonus por rating y reseñas. "
        "Puede subir productos un poco menos parecidos.",
    )
    custom_floor = st.checkbox("Ajustar piso de similitud", help="Si no, se usa el del modelo.")
    min_similarity = st.slider("Piso de similitud", 0.0, 1.0, 0.5, 0.01) if custom_floor else None
    st.caption(f"API: {API_URL}")

common = {"k": k}
if rerank:
    common["rerank"] = "true"
if min_similarity is not None:
    common["min_similarity"] = min_similarity

st.title("Recomendación de productos")
st.caption("Búsqueda y recomendación por similitud de texto (embeddings + ChromaDB).")
with st.expander("¿Qué productos hay en el catálogo?"):
    st.markdown(
        "728 productos de Amazon US: casi todo **ropa (88 %) y calzado (11 %)**. "
        "No hay joyas ni relojes (aunque la categoría de Amazon se llame «Clothing, Shoes & Jewelry»), "
        "bolsos, gorros, lentes, electrónica, muebles ni libros, así que una búsqueda como `gpu` no devuelve nada. "
        "Accesorios hay muy pocos (2 cinturones y unas medias de bebé).\n\n"
        "- **Hombre:** 454 · **Mujer:** 162 · **Bebé:** 35 · **Niños:** 33 · otros: 44\n"
        "- **Incluye** unas 50 prendas tradicionales de India (saris, lehengas, kurtas, dhotis).\n"
        "- **Lo más común:** jeans, polo shirts, t-shirts, blouses, active shorts, boxer briefs, "
        "sneakers, running shoes, sweatpants, tunics, dresses, suits\n"
        "- **Marcas (285):** Hanes, Amazon Essentials, Under Armour, Lee, adidas, Polo Ralph Lauren, "
        "Skechers, Nautica, entre otras"
    )

# --- Producto seleccionado -> similares -------------------------------------
if "asin" in st.session_state:
    asin = st.session_state["asin"]
    data = call_api(f"/recommend/{asin}", same_category=same_category, **common)
    if st.button("← Volver a la búsqueda"):
        del st.session_state["asin"]
        st.rerun()
    if data:
        st.subheader("Producto de referencia")
        left, _ = st.columns([1, 3])
        with left:
            show_card(data["product"], key="reference", with_button=False)
        st.subheader(f"Productos similares ({len(data['recommendations'])})")
        if data["recommendations"]:
            show_grid(data["recommendations"], "rec")
        else:
            st.info("No hay productos por encima del piso de similitud. Probá bajarlo en la barra lateral.")
    st.stop()

# --- Búsqueda de texto libre -------------------------------------------------
query = st.text_input(
    "Buscar productos (en inglés)", placeholder="running shoes · polo shirt · nautica"
)
if query:
    data = call_api("/search", q=query, **common)
    if data:
        if data["results"]:
            st.subheader(f"{len(data['results'])} resultados")
            show_grid(data["results"], "search")
        else:
            st.info("Sin resultados. Recordá que el catálogo es solo ropa y calzado. También podés bajar el piso de similitud.")
else:
    st.info("Escribí una búsqueda en inglés, o ingresá un ASIN abajo.")
    asin_input = st.text_input("…o ver similares de un ASIN", placeholder="B0B59BJG6Y")
    if asin_input:
        st.session_state["asin"] = asin_input.strip()
        st.rerun()
