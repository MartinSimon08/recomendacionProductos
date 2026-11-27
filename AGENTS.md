# AGENTS.md

## Qué es este proyecto
Motor de recomendación de productos ("more like this"): dado un producto, encontrar
productos similares por descripción de texto. Ver `readme.md` para la propuesta original.

Pipeline: texto de producto → embeddings (Sentence-BERT) → índice vectorial (ChromaDB) →
API de búsqueda por similitud (FastAPI).

## Stack y decisiones tomadas
- **Dataset**: "Amazon E-commerce Products & Reviews Dataset" de Kaggle (autor en la página:
  AlokTheDataGuy, licencia MIT, https://www.kaggle.com/datasets/lazylad99/amazon-e-commerce-product-and-review-dataset).
  `amazon/products.csv` tiene 728 productos y 34 columnas; es el dataset completo (la
  página lista 728 `asin` únicos y 6.54 MB entre los dos archivos), no un subset. También
  hay `amazon/reviews.csv` (6.327 reseñas de 700 productos, ~10 por producto): se resume por
  producto en `preprocess.py` y se usa para mostrar reseñas y reordenar por calidad.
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
   product_description + customer_review_summary). Además une un resumen de `reviews.csv`
   por producto: review_count, review_positive (% de 4-5★), review_sentiment (promedio),
   top_review/critical_review (+ título): la reseña positiva y la crítica con más votos
   (`helpfulVoteCount`), recortadas a 300 caracteres. NO entran al embedding, solo a metadata.
3. ✅ `src/embed.py`: embeddings de `text_for_embedding` con `intfloat/multilingual-e5-small`
   (normalizados) y carga a ChromaDB en `data/chroma` (colección `products_e5`, distancia
   coseno, se recrea en cada corrida). Metadata: asin, price_value, rating_stars,
   rating_count, all_images, product_url, availability, breadcrumbs, department y el resumen
   de reseñas.
   `rating_stars`/`rating_count` vienen como texto ("4.6 out of 5 stars", "1,654 ratings")
   y se parsean a número; sin dato queda en 0 (Chroma no admite nulos).
4. ✅ `src/api.py`: `GET /recommend/{asin}` (k, min_similarity, same_category, model) y
   `GET /search?q=` (texto libre). Deduplican variantes (mismo título) y devuelven
   `similarity = 1 - distancia`. `min_similarity` por defecto sale de `MODELS` (por modelo).
   `rerank=true` (+ `rerank_weight`, default 0.05) reordena por similitud + peso*calidad y agrega
   `score`; todo producto trae `quality` (0-1). La fórmula está en `src/ranking.py`: rating
   bayesiano del catálogo (70%) + sentimiento de reseñas (30%), ambos corregidos por cantidad.
5. ✅ `src/evaluate.py` (comparación reproducible de modelos) y `src/streamlit_app.py`
   (interfaz web, servicio `streamlit` en `localhost:8501`, consume la API; Streamlit 1.38.0:
   usar `use_column_width`, no `use_container_width`).
6. ✅ `tests/` (pytest, 62 tests): API con un índice de juguete (vectores 2D a mano + modelo
   falso, sin tocar `data/chroma` gracias a la variable `CHROMA_PATH`), `embed`, `preprocess` y
   `ranking`. Correr: `docker compose exec api pip install -r requirements-dev.txt` y
   `docker compose exec api python -m pytest` (el compose monta `tests/`; un contenedor creado
   antes de ese cambio necesita `docker compose up -d` o `docker cp tests ...`). Se verificó que
   los tests detectan errores rompiendo el código a propósito.
7. **Decisión: el proyecto queda en inglés.** El catálogo es inglés y el español rinde menos
   de la mitad (30 tipos de producto, e5: 0.30 contra 0.69-0.74 en inglés; singular/plural no
   cambia nada en español). Se descartó traducir las consultas ES→EN (opus-mt local o LLM) por
   costo/complejidad; si se retoma, medirlo con las 30 consultas antes de activarlo.
   ⬜ Pendientes: búsqueda híbrida con palabras
   clave (consultas de marca como "nautica" devuelven relleno tras los 6 productos reales);
   usar el texto de las reseñas en la búsqueda. Un corte relativo contra el mejor resultado se probó
   y no mejora en general (ES no cambia).

## Modelos de embeddings (evaluados)
`src/embed.py` define `MODELS` (hoy solo `e5`); cada modelo tendría su colección en Chroma (los
vectores de modelos distintos no son comparables). Generar índice: `python src/embed.py e5`.
**Único modelo: `e5`** (`intfloat/multilingual-e5-small`, requiere
prefijos `passage: ` / `query: `, ya incluidos). El catálogo está en inglés (Amazon US).

Evaluación (16 consultas EN/ES con categoría de `breadcrumbs` como verdad + 150 productos):
| | minilm | e5 |
|---|---|---|
| P@10 búsqueda EN | 0.61 | **0.71** |
| P@10 búsqueda ES | 0.14 | **0.48** |
| recomendación, misma hoja+depto | 0.44 | **0.45** |
Eliminados del proyecto (código, índice y pesos): `all-MiniLM-L6-v2` (columna minilm arriba) y
`paraphrase-multilingual-MiniLM-L12-v2` (peor en todo: 0.38 / 0.17 / 0.30). Sus resultados quedan
como justificación de la elección de e5.
Límites: pocas consultas armadas a mano; `text_for_embedding` incluye los breadcrumbs, lo que
favorece la categoría (igual para los modelos). La escala de similitud de e5 está comprimida
(0.82–0.94): la cifra es poco informativa. Los pisos `min_similarity_*` por modelo son
suaves a propósito: con umbrales más altos (p. ej. 0.89 en e5) el Dickies y las búsquedas
en español quedaban con lista vacía.

## Reseñas y reordenamiento (hallazgos)
- `reviews.csv` es una muestra representativa: el promedio de sus estrellas se correlaciona 0.77
  con `rating_stars` del catálogo (que sale de todas las calificaciones y es mejor para el
  promedio). `sentiment_score` va de -1 a 1 (la página de Kaggle dice 0-1, es incorrecto), sube con
  las estrellas (0.00 con 1★, 0.35 con 5★) pero por producto se correlaciona solo 0.31 con el rating.
- No hay identificador de usuario en las reseñas: no hay filtrado colaborativo posible.
- Peso del rerank medido con `evaluate.py --rerank-weights` (e5, búsqueda P@10 / calidad media):
  0 → 0.706/0.667; 0.05 → 0.700/0.699; 0.10 → 0.675/0.721; 0.40 → 0.588/0.751. Se dejó 0.05, apagado
  por defecto. La calidad no tiene verdad de referencia: solo se verifica que suba sin romper relevancia.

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
