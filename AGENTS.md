# AGENTS.md

## Qué es este proyecto
Motor de recomendación de productos ("more like this"): dado un producto, encontrar
productos similares por descripción de texto. Ver `readme.md` para la propuesta original.

Pipeline: texto de producto → embeddings (Sentence-BERT) → índice vectorial (ChromaDB) →
API de búsqueda por similitud (FastAPI).

## Stack y decisiones tomadas
- **Dataset**: `amazon/products.csv` (728 productos, no 200k — el CSV descargado es un
  subset chico, no la versión completa de Kaggle). También hay `amazon/reviews.csv`,
  que **no se usa** en el MVP (podría sumar como filtro de calidad/ranking más adelante).
- Se evaluó también un dataset de MeLi (MeLi Data Challenge 2020) pero se descartó: sus
  ítems solo tienen `title` corto (~51 caracteres promedio) sin descripción, insuficiente
  para embeddings de contenido. Era más apto para recomendación por comportamiento de
  sesión (colaborativo), no por similitud de contenido. Se borró del proyecto.
- **Base vectorial**: ChromaDB (no FAISS). Se eligió por simplicidad para alguien nuevo en
  el tema: persiste sola a disco y guarda metadata junto al vector, sin manejo manual de
  índice que sí requiere FAISS.
- **Entorno**: Docker + docker-compose. El usuario controla los `docker compose build/up`
  manualmente — el agente no debe correr builds/levantar contenedores sin autorización
  explícita cada vez.

## Estado del pipeline
1. ✅ Estructura del proyecto + Docker (`Dockerfile`, `docker-compose.yml`) funcionando,
   expone la API en `localhost:8000` (health check en `/health`).
2. ✅ `src/preprocess.py`: lee `amazon/products.csv`, filtra de 34 a 14 columnas
   relevantes, limpia texto y genera `data/products_clean.csv` con columna
   `text_for_embedding` (combinación de title + brand_name + breadcrumbs + about_item +
   product_description + customer_review_summary).
3. ✅ `src/embed.py`: embeddings de `text_for_embedding` con `all-MiniLM-L6-v2`
   (normalizados) y carga a ChromaDB en `data/chroma` (colección `products`, distancia
   coseno, se recrea en cada corrida). Metadata: asin, price_value, rating_stars,
   rating_count, all_images, product_url, availability, breadcrumbs, department.
   `rating_stars`/`rating_count` vienen como texto ("4.6 out of 5 stars", "1,654 ratings")
   y se parsean a número; sin dato queda en 0 (Chroma no admite nulos).
4. ✅ Endpoint `GET /recommend/{asin}?k=5&min_similarity=0.6&same_category=false` en
   `src/api.py`. Deduplica variantes (mismo título) y devuelve `similarity = 1 - distancia`.
5. ⬜ Pendientes: `/search?q=` (texto libre), rerank por calidad (rating), README, tests.

## Modelos de embeddings (evaluados)
`src/embed.py` define `MODELS`; cada uno tiene su colección en Chroma (los vectores de
modelos distintos no son comparables). Generar índice: `python src/embed.py <minilm|multilingual|e5>`;
la API elige con `?model=`. **Default: `e5`** (`intfloat/multilingual-e5-small`, requiere
prefijos `passage: ` / `query: `, ya incluidos). El catálogo está en inglés (Amazon US).

Evaluación (16 consultas EN/ES con categoría de `breadcrumbs` como verdad + 150 productos):
| | minilm | multilingual | e5 |
|---|---|---|---|
| P@10 búsqueda EN | 0.61 | 0.38 | **0.71** |
| P@10 búsqueda ES | 0.14 | 0.17 | **0.48** |
| recomendación, misma hoja+depto | 0.44 | 0.30 | **0.45** |
Límites: pocas consultas armadas a mano; `text_for_embedding` incluye los breadcrumbs, lo que
favorece la categoría (igual para los tres). La escala de similitud de e5 está comprimida
(0.82–0.94): la cifra es poco informativa. Los pisos `min_similarity_*` por modelo son
suaves a propósito: con umbrales más altos (p. ej. 0.89 en e5) el Dickies y las búsquedas
en español quedaban con lista vacía.

## Calibración de similitud (hallazgos)
- El rango de `similarity` depende de la categoría: polos 0.76–0.89, pantalón Dickies
  0.60–0.70. Un umbral absoluto alto no sirve para todos; `min_similarity=0.6` es solo un
  piso de seguridad.
- La similitud de texto mezcla tipos de producto por marca (ej. remera Dickies recomendada
  para un pantalón Dickies) y ropa de niños con la de hombres. `same_category=true` lo
  arregla: filtra por `department` en Chroma y exige un nivel de `breadcrumbs` en común
  (las hojas solas son inconsistentes: el Dickies es `Uniforms, Work & Safety › ... › Pants`
  y el resto `Clothing › Pants › Casual/Dress`).

## Columnas de `amazon/products.csv`
El original tiene 34 columnas. Se descartaron 20 por ser ruido para este caso de uso
(`s.no`, `scrape_time`, `seller_name`, `seller_page_url`, `brand_page_url`,
`delivery_date`, `fastest_delivery_date`, `default_variant/0,1,2`, `model_number`,
`manufacturer`, `best_sellers_rank`, `rank_1`, `list_price`, `recent_purchases`,
`rating_distribution/1star..5star`).

Quedan 14 (13 originales + `text_for_embedding`):
- Para el texto combinado: `title`, `brand_name`, `breadcrumbs`, `about_item`,
  `product_description`, `customer_review_summary`.
- Metadata (no van al embedding, se devuelven en la respuesta de la API): `asin`,
  `price_value`, `rating_stars`, `rating_count`, `all_images`, `product_url`,
  `availability`.

## Gotcha de datos importante
`about_item` y `product_description` vienen de bullets de Amazon scrapeados **sin
separador entre uno y otro** (ej. `"...casual dayEffortless Style:..."`, donde "day"
cierra un bullet y "Effortless Style" abre el siguiente). Afectaba al 56.6% de las filas
y degradaba la calidad del embedding. Se arregló en `preprocess.py` con una regla que
inserta un espacio en el patrón minúscula→mayúscula (`clean_text(..., split_glued_words=True)`),
aplicada solo a esas dos columnas (no a `title`/`brand_name`, para no romper nombres
tipo "iPhone" o "PowerColor").

## Convenciones
- `amazon/` y `data/` están en `.gitignore` (datasets y outputs derivados, no van al repo).
- El agente no corre `docker compose build`/`up` por su cuenta — el usuario los ejecuta y
  pega el output cuando hace falta diagnosticar algo.
- Dentro del contenedor, `src/`, `data/` y `amazon/` están montados como volúmenes, así que
  scripts se pueden correr con `docker compose exec api python src/<script>.py` sin
  rebuildear la imagen.
