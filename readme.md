# Recomendación de productos

Dado un producto, busca otros parecidos a partir de su descripción. También se puede buscar con texto libre, por ejemplo "running shoes". Usa embeddings de texto, ChromaDB y una API hecha con FastAPI, y tiene una interfaz web en Streamlit.

Las búsquedas tienen que ir en inglés. El catálogo es de Amazon US y está en inglés, y en español los resultados son bastante peores (más abajo cuento cuánto).

Lo hice para aprender cómo funcionan las bases vectoriales, así que además de hacerlo andar dediqué tiempo a comparar modelos y a medir qué tan bien funcionaba cada cosa.

## Cómo funciona

```
products.csv → preprocess.py → products_clean.csv → embed.py → ChromaDB → API
```

`preprocess.py` limpia el CSV de productos y arma un texto por producto con el título, la marca, la categoría, la descripción y el resumen de reseñas. También resume `reviews.csv` por producto.

`embed.py` convierte ese texto en un vector con un modelo de Sentence Transformers y lo guarda en ChromaDB, junto con los datos del producto (precio, rating, imágenes, link y el resumen de reseñas).

La API busca en ChromaDB los vectores más cercanos por similitud coseno.

## Datos

Usé el [Amazon E-commerce Products & Reviews Dataset](https://www.kaggle.com/datasets/lazylad99/amazon-e-commerce-product-and-review-dataset) de Kaggle (licencia MIT). Tiene 728 productos en `products.csv` y 6.327 reseñas, de 700 de esos productos, en `reviews.csv`.

Casi todo es ropa (88 %) y calzado (11 %), más tres accesorios. No hay joyas, relojes, bolsos ni electrónica, aunque la categoría de Amazon se llame "Clothing, Shoes & Jewelry". Si se busca "gpu" no devuelve nada, y está bien que sea así. Hay unos 50 productos de ropa tradicional de India (saris, kurtas, dhotis). Lo más común son jeans (72), polos (60) y remeras (59). En total hay 285 marcas.

Los datos no están en el repositorio. Hay que bajar el dataset y dejar los dos CSV en `amazon/`.

## Cómo correrlo

Hace falta Docker.

```bash
docker compose build
docker compose up -d

docker compose exec api python src/preprocess.py
docker compose exec api python src/embed.py e5
```

La primera vez, `embed.py` descarga el modelo (unos 470 MB), que queda guardado en un volumen.

Con eso quedan dos servicios: la API en `http://localhost:8000` (la documentación interactiva está en `/docs`) y la interfaz web en `http://localhost:8501`. La primera búsqueda después de levantar tarda unos segundos porque carga el modelo.

## API

### `GET /recommend/{asin}`

Devuelve los productos más parecidos a uno dado. El `asin` es el identificador de Amazon, por ejemplo `B0B59BJG6Y`.

| Parámetro | Qué hace |
|---|---|
| `k` | Cantidad de resultados, de 1 a 50 (por defecto 5) |
| `same_category` | Con `true` solo devuelve productos del mismo departamento y con alguna categoría en común |
| `min_similarity` | Similitud mínima. Si no se pasa, usa un valor por defecto |
| `rerank` | Con `true` reordena sumando un bonus por calidad (ver más abajo) y agrega el campo `score` |
| `rerank_weight` | Cuánto pesa la calidad al reordenar, de 0 a 1 (por defecto 0.05) |

```bash
curl "localhost:8000/recommend/B0D36NX7KC?k=3&same_category=true"
```

### `GET /search`

Busca por texto libre, en inglés. Acepta los mismos `k`, `min_similarity`, `rerank` y `rerank_weight`.

```bash
curl "localhost:8000/search?q=running%20shoes&k=5"
```

Cada resultado trae el título, el precio, el rating, las imágenes, el link, el resumen de reseñas, `quality` (de 0 a 1) y `similarity`, que es `1 - distancia coseno`.

## Interfaz web

Está en `http://localhost:8501` y le pide todo a la API. Permite buscar, ver los productos parecidos a uno y leer las reseñas más útiles de cada producto, una a favor y una en contra. En la barra lateral se ajusta cuántos resultados mostrar, si se filtra por misma categoría y si se priorizan los mejor valorados.

## Modelo de embeddings

Uso `intfloat/multilingual-e5-small`. Antes probé `all-MiniLM-L6-v2` y `paraphrase-multilingual-MiniLM-L12-v2`, y después de compararlos saqué los dos. El código quedó preparado para sumar otros modelos (el diccionario `MODELS` de `embed.py`), cada uno con su propio índice, porque los vectores de modelos distintos no se pueden comparar entre sí.

Para comparar escribí `src/evaluate.py`, que toma la categoría del catálogo como respuesta correcta:

- Búsqueda: 16 consultas, cada una en inglés y en español. Se cuenta cuántos de los primeros 10 resultados son de la categoría esperada (P@10).
- Recomendación: 150 productos al azar. Se cuenta cuántos de sus 5 vecinos comparten departamento y categoría final con el original.

| | minilm | e5 |
|---|---|---|
| Búsqueda en inglés, P@10 | 0.61 | 0.71 |
| Búsqueda en español, P@10 | 0.14 | 0.48 |
| Recomendación, misma categoría | 0.44 | 0.45 |

El otro modelo multilingüe fue el peor en todo (0.38, 0.17 y 0.30). Está pensado para comparar frases parecidas, no para buscar.

Son pocas consultas y las armé a mano, así que las diferencias chicas no dicen mucho. Además, el texto que se convierte en vector incluye la categoría, lo que ayuda a encontrarla, aunque pasa igual con todos los modelos.

```bash
docker compose exec api python src/evaluate.py
```

## Reseñas y calidad

De `reviews.csv` salen dos cosas.

Primero, un resumen por producto: cuántas reseñas tiene, qué porcentaje son positivas (4 o 5 estrellas), el sentimiento promedio y dos reseñas para mostrar, la positiva y la crítica (1 a 3 estrellas) con más votos de utilidad.

Segundo, un reordenamiento opcional por calidad. La calidad de un producto va de 0 a 1 y mezcla el rating de `products.csv` (70 %) con el sentimiento de las reseñas (30 %). En los dos casos hago una corrección para que 5 estrellas con 3 calificaciones valga menos que 4.7 con 3.000. El rating pesa más porque sale de todas las calificaciones, y las reseñas son una muestra de unas 10 por producto. El orden final es la similitud más la calidad por un peso chico.

Para elegir ese peso medí cuánta relevancia se pierde y cuánto sube la calidad de lo que se devuelve (`python src/evaluate.py --rerank-weights 0.05 0.1`):

| Peso | Búsqueda P@10 | Calidad media | Recomendación, misma categoría | Calidad media |
|---|---|---|---|---|
| 0 (sin reordenar) | 0.706 | 0.667 | 0.451 | 0.679 |
| 0.05 | 0.700 | 0.699 | 0.452 | 0.694 |
| 0.10 | 0.675 | 0.721 | 0.441 | 0.708 |
| 0.40 | 0.588 | 0.751 | 0.416 | 0.743 |

Con 0.05 la relevancia casi no cambia y la calidad media sube un 5 %, así que ese es el valor por defecto. Con pesos más altos los resultados se alejan de lo que se buscó. El reordenamiento viene apagado.

No hay forma de comprobar que el resultado sea mejor para quien busca, porque los datos no tienen una respuesta correcta sobre calidad. Solo se verifica que la calidad suba sin arruinar la relevancia. Y el `sentiment_score` del dataset es una señal débil: por producto se correlaciona apenas 0.31 con el rating, por eso pesa menos.

## Tests

Los tests usan un índice de juguete con vectores armados a mano, así que no necesitan el modelo ni el índice real. Cubren la API, el procesamiento de los datos y el cálculo de calidad.

```bash
docker compose exec api pip install -r requirements-dev.txt
docker compose exec api python -m pytest
```

Lo que se instala con `pip` dentro del contenedor se pierde cuando se lo recrea, y hay que repetirlo.

## Limitaciones

- En español rinde menos de la mitad que en inglés (0.30 contra entre 0.69 y 0.74 de precisión con e5, probando 30 tipos de producto). Por eso decidí no darle soporte. Escribir en singular o en plural casi no cambia el resultado.
- Si no hay suficientes productos relevantes, igual devuelve `k` resultados y completa con lo menos lejano. Con "nautica" encuentra los 6 productos de esa marca y después rellena con otros que no tienen nada que ver.
- La similitud no se puede comparar entre modelos ni entre categorías. Con e5 casi todos los valores caen entre 0.80 y 0.95, así que sirve para ordenar pero no como puntaje. Los mínimos por defecto son bajos a propósito: con umbrales más altos algunas consultas se quedaban sin resultados.
- Sin `same_category`, la marca pesa mucho. A un pantalón Dickies le puede aparecer una remera Dickies entre los primeros.
- ChromaDB no admite valores nulos, así que los productos sin rating figuran con 0. Para la calidad se tratan como un producto promedio y no como uno malo.
- Hay 28 productos sin ninguna reseña.

## Para mejorar

- Combinar la búsqueda por vectores con una por palabras clave, para marcas y términos exactos.
- Usar el texto de las reseñas en la búsqueda, para que entienda cosas como "runs small" o "very comfortable".
- Traducir las consultas en español al inglés antes de buscar.

## Estructura

```
src/
  preprocess.py     limpieza de datos y resumen de reseñas
  embed.py          embeddings y carga a ChromaDB
  api.py            API
  ranking.py        cálculo de calidad y reordenamiento
  streamlit_app.py  interfaz web
  evaluate.py       evaluación del modelo y del reordenamiento
tests/              tests
amazon/             datos originales (no versionados)
data/               datos procesados e índice (no versionados)
```
