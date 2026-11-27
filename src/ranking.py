"""Puntaje de calidad de un producto y reordenamiento de resultados.

La calidad combina dos señales, las dos entre 0 y 1:
- Rating del catálogo (products.csv), corregido con un promedio bayesiano: un producto con
  5 estrellas y 3 calificaciones vale menos que uno con 4.7 y 3000.
- Sentimiento de las reseñas (reviews.csv), corregido igual: con pocas reseñas se acerca al
  promedio del catálogo.

El rating pesa más porque sale de todas las calificaciones, mientras que reviews.csv es una
muestra de unas 10 reseñas por producto y `sentiment_score` es una señal ruidosa (por
producto se correlaciona 0.31 con el rating del catálogo).
"""

# Rating: mediana de rating_stars del catálogo y "calificaciones virtuales" a su favor.
PRIOR_RATING = 4.4
PRIOR_RATING_WEIGHT = 20
RATING_MIN, RATING_MAX = 3.0, 5.0  # rango observado en el catálogo: 3.0 a 4.9

# Sentimiento: el promedio por producto va de -0.03 a 0.56 (mediana 0.30).
PRIOR_SENTIMENT = 0.30
PRIOR_SENTIMENT_WEIGHT = 5
SENTIMENT_MAX = 0.5

RATING_SHARE = 0.7  # peso del rating en la calidad; el resto es sentimiento

# Cuánto pesa la calidad frente a la similitud al reordenar. Ver evaluate.py --rerank.
DEFAULT_RERANK_WEIGHT = 0.05


def _clip(value: float) -> float:
    return max(0.0, min(1.0, value))


def rating_part(rating_stars: float, rating_count: float) -> float:
    """Rating bayesiano normalizado a 0-1. Sin calificaciones, vale lo que el promedio."""
    if rating_count <= 0 or rating_stars <= 0:
        adjusted = PRIOR_RATING
    else:
        adjusted = (PRIOR_RATING_WEIGHT * PRIOR_RATING + rating_count * rating_stars) / (
            PRIOR_RATING_WEIGHT + rating_count
        )
    return _clip((adjusted - RATING_MIN) / (RATING_MAX - RATING_MIN))


def sentiment_part(review_sentiment: float, review_count: float) -> float:
    """Sentimiento medio de las reseñas normalizado a 0-1. Sin reseñas, el promedio."""
    count = max(review_count, 0)
    adjusted = (PRIOR_SENTIMENT_WEIGHT * PRIOR_SENTIMENT + count * review_sentiment) / (
        PRIOR_SENTIMENT_WEIGHT + count
    )
    return _clip(adjusted / SENTIMENT_MAX)


def quality(metadata: dict) -> float:
    """Calidad de un producto entre 0 y 1, a partir de su metadata en Chroma."""
    rating = rating_part(
        metadata.get("rating_stars", 0) or 0, metadata.get("rating_count", 0) or 0
    )
    sentiment = sentiment_part(
        metadata.get("review_sentiment", 0) or 0, metadata.get("review_count", 0) or 0
    )
    return RATING_SHARE * rating + (1 - RATING_SHARE) * sentiment


def rerank_score(similarity: float, metadata: dict, weight: float = DEFAULT_RERANK_WEIGHT) -> float:
    """Similitud más un bonus por calidad. Con weight=0 el orden no cambia."""
    return similarity + weight * quality(metadata)
