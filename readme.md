# Recomendación de productos

Dado un producto, encuentra otros parecidos a partir de su descripción. También permite buscar con texto libre, como "running shoes". Funciona con embeddings de texto, una base vectorial y una API.

> **Las búsquedas tienen que escribirse en inglés.** El catálogo es de Amazon US y está en inglés. En español los resultados son mucho peores (ver [Limitaciones](#limitaciones)), y por eso el proyecto no le da soporte.

Lo armé para aprender cómo funcionan los buscadores por similitud y las bases vectoriales, así que parte de lo que hay acá es comparar opciones y medir qué tan bien andan, no solo hacer que funcione.

## Cómo funciona

```
products.csv → preprocess.py → products_clean.csv → embed.py → ChromaDB → API (FastAPI)
```

1. `preprocess.py` limpia el CSV original, se queda con las columnas útiles y arma un texto por producto uniendo título, marca, categoría, descripción y resumen de reseñas.
2. `embed.py` convierte ese texto en un vector con un modelo de Sentence Transformers y lo guarda en ChromaDB junto con los datos del producto (precio, rating, imágenes, link).
3. La API busca en ChromaDB los vectores más cercanos por similitud coseno.

## Datos

El dataset es [Amazon E-commerce Products & Reviews Dataset](https://www.kaggle.com/datasets/lazylad99/amazon-e-commerce-product-and-review-dataset), de Kaggle (licencia MIT). Son 728 productos de Amazon, casi todos de ropa y calzado, con las descripciones en inglés. Trae dos archivos: `products.csv` y `reviews.csv`. Las reseñas por ahora no se usan.

### Qué hay en el catálogo

Casi todo es **ropa (88 %) y calzado (11 %)**. Accesorios hay muy pocos (dos cinturones y unas medias de bebé). No hay joyas ni relojes, aunque la categoría de Amazon se llame "Clothing, Shoes & Jewelry", ni bolsos, gorros, lentes, electrónica, muebles o libros. Buscar algo como `gpu` no devuelve resultados.

- Por departamento: hombre 454, mujer 162, bebé 35, niños 33, y 44 de otros rubros (ropa deportiva específica, disfraces, etc.).
- Lo más común: jeans (72), polos (60), remeras (59), blusas (34), shorts deportivos (28), boxers (28), zapatillas urbanas (24) y de running (22).
- Unos 50 productos son ropa tradicional de India (saris, lehengas, kurtas, dhotis).
- 285 marcas distintas: Hanes, Amazon Essentials, Under Armour, Lee, adidas, Polo Ralph Lauren, Skechers, entre otras.

Los datos no están en el repositorio. Para correr el proyecto hay que bajar el dataset y poner los CSV en `amazon/`.

## Cómo correrlo

Hace falta Docker.

```bash
docker compose build
docker compose up -d

# limpia los datos y genera el índice (la primera vez descarga el modelo)
docker compose exec api python src/preprocess.py
docker compose exec api python src/embed.py e5
```

`docker compose up` levanta dos servicios: la API en `http://localhost:8000` (con la documentación interactiva en `/docs`) y la interfaz web en `http://localhost:8501`.

## Endpoints

### `GET /recommend/{asin}`

Devuelve los productos más parecidos a uno dado. El `asin` es el identificador de Amazon, por ejemplo `B0B59BJG6Y`.

| Parámetro | Descripción |
|---|---|
| `k` | Cantidad de resultados (1 a 50, por defecto 5) |
| `same_category` | Si es `true`, solo devuelve productos del mismo departamento y con una categoría en común |
| `min_similarity` | Similitud mínima. Si no se indica, se usa un valor por defecto según el modelo |

```bash
curl "localhost:8000/recommend/B0D36NX7KC?k=3&same_category=true"
```

### `GET /search`

Busca por texto libre. **La consulta tiene que estar en inglés**, porque el catálogo está en inglés.

```bash
curl "localhost:8000/search?q=running%20shoes&k=5"
```

Cada resultado trae el título, el precio, el rating, las imágenes, el link y el campo `similarity`, que es `1 - distancia coseno`.

## Interfaz web

Hecha con Streamlit, en `http://localhost:8501`. No accede a ChromaDB directamente: le pide todo a la API. Tiene un buscador de texto, y cada resultado muestra la imagen, el precio, el rating, la categoría y la similitud. El botón "Ver similares" abre las recomendaciones de ese producto. En la barra lateral se puede elegir la cantidad de resultados, el filtro de misma categoría y el piso de similitud.

## Modelos

Uso un solo modelo de embeddings: `intfloat/multilingual-e5-small`. El índice se genera con `python src/embed.py e5`. El código está preparado para sumar otros modelos (el diccionario `MODELS` de `embed.py`), cada uno con su propio índice, porque los vectores de modelos distintos no se pueden comparar entre sí.

Elegí e5 después de comparar tres modelos. Los otros dos los saqué del proyecto.
### Evaluación

`src/evaluate.py` mide la calidad del modelo contra la API en marcha. Toma como respuesta correcta la categoría del catálogo:

- **Búsqueda:** 16 consultas, cada una en inglés y en español. Un resultado cuenta como acierto si el producto es de la categoría esperada. Se mide la precisión en los primeros 10 resultados (P@10).
- **Recomendación:** 150 productos al azar. Un vecino cuenta como acierto si comparte departamento y categoría final con el producto original.

Resultados de la comparación que hice para elegir el modelo (`all-MiniLM-L6-v2` contra e5):

| | minilm | e5 |
|---|---|---|
| Búsqueda en inglés, P@10 | 0.61 | 0.71 |
| Búsqueda en español, P@10 | 0.14 | 0.48 |
| Recomendación, misma categoría | 0.44 | 0.45 |

Probé también `paraphrase-multilingual-MiniLM-L12-v2` y lo saqué: fue el peor en todo (0.38 en búsqueda en inglés, 0.17 en español y 0.30 en recomendación), porque está pensado para comparar frases parecidas y no para buscar.

Son pocas consultas y las armé a mano, así que las diferencias chicas no significan mucho. Además, el texto que se convierte en vector incluye la categoría, lo que ayuda a encontrarla. Eso pasa igual con los dos modelos.

```bash
python src/evaluate.py
```

## Limitaciones

- El proyecto funciona en inglés. El catálogo está en inglés, así que las búsquedas también tienen que ir en inglés. Probé en español y rinde menos de la mitad (precisión 0.30 contra 0.69 a 0.74 en inglés con e5, sobre 30 tipos de producto), así que decidí no darle soporte. Escribir en singular o en plural casi no cambia el resultado.
- Si no hay suficientes productos relevantes, el buscador igual devuelve `k` resultados y completa con lo menos lejano. Por ejemplo, "nautica" encuentra los 6 productos de esa marca y después rellena con otros que no tienen que ver.
- La similitud no es comparable entre modelos ni entre categorías. Con e5 casi todos los valores caen entre 0.80 y 0.95, así que sirve más para ordenar que como puntaje. Los valores mínimos por defecto son suaves a propósito: con umbrales más altos algunas consultas quedaban sin resultados.
- Sin `same_category`, la marca pesa bastante. A un pantalón Dickies le puede aparecer una remera Dickies entre los primeros.
- Los productos sin rating figuran con 0, porque ChromaDB no admite valores nulos.

## Ideas pendientes

- Si se quisiera soportar español, traducir las consultas al inglés antes de buscar.
- Combinar la búsqueda por vectores con búsqueda por palabras clave, para marcas y términos exactos.
- Usar el rating y las reseñas para ordenar los resultados.
- Tests de los endpoints.

## Estructura

```
src/
  preprocess.py   limpieza de datos
  embed.py        embeddings y carga a ChromaDB
  api.py          API
  streamlit_app.py  interfaz web
  evaluate.py     comparación de modelos
amazon/           datos originales (no versionados)
data/             datos procesados e índice (no versionados)
```
