"""Evalúa los modelos de embeddings contra la API en marcha.

Usa la categoría del catálogo (`breadcrumbs`) como "respuesta correcta":
- Búsqueda: 16 consultas en inglés y español; un resultado acierta si su categoría
  coincide con la esperada. Métricas: precisión@10 y MRR.
- Recomendación: N productos al azar; un vecino acierta si comparte departamento y
  categoría final (hoja) con el producto consultado. Métricas: precisión@5 por hoja y
  por departamento.

Uso (con la API levantada y los índices generados con embed.py):
    python src/evaluate.py                       # evalúa e5
    python src/evaluate.py --models e5 otro      # compara varios (si hay más de uno)
    python src/evaluate.py --rerank-weights 0.02 0.05 0.1   # costo/beneficio de reordenar por calidad
    docker compose exec api python src/evaluate.py

Reordenar por calidad (--rerank-weights): para cada peso mide cuánta relevancia se pierde
(misma métrica de categoría) y cuánto sube la calidad media de lo que se devuelve. El peso
0 es el orden por similitud, sin reordenar. La calidad no tiene "respuesta correcta" en los
datos, así que solo se puede verificar que suba sin romper la relevancia.

Limitaciones: pocas consultas armadas a mano, y `text_for_embedding` incluye los
breadcrumbs, lo que favorece encontrar la categoría (igual para todos los modelos).
Solo usa la librería estándar.
"""

import argparse
import csv
import json
import random
import statistics as st
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "products_clean.csv"
SEARCH_K = 10
RECOMMEND_K = 5
SEED = 7


def load_paths() -> dict[str, list[str]]:
    """asin -> niveles de breadcrumbs (sin vacíos)."""
    csv.field_size_limit(10**9)
    with open(DATA_PATH, encoding="utf-8") as f:
        return {
            r["asin"]: [p.strip() for p in r["breadcrumbs"].split("›") if p.strip()]
            for r in csv.DictReader(f)
        }


def make_relevance(paths: dict, department: str, leaves: list[str]):
    def is_relevant(asin: str) -> bool:
        path = paths[asin]
        return len(path) > 1 and path[1] == department and any(leaf in path for leaf in leaves)

    return is_relevant


def build_queries(paths: dict):
    """(consulta en inglés, consulta en español, función de relevancia)."""
    rel = lambda dept, *leaves: make_relevance(paths, dept, list(leaves))  # noqa: E731
    return [
        ("polo shirts for men", "polos para hombre", rel("Men", "Polos")),
        ("jeans for men", "jeans para hombre", rel("Men", "Jeans")),
        ("men's t-shirts", "camisetas para hombre", rel("Men", "T-Shirts")),
        ("women's blouse", "blusa para mujer", rel("Women", "Blouses & Button-Down Shirts")),
        ("boxer briefs for men", "calzoncillos para hombre", rel("Men", "Boxer Briefs", "Boxers", "Briefs")),
        ("running shoes for men", "zapatillas para correr de hombre", rel("Men", "Road Running")),
        ("athletic shorts for men", "pantalones cortos deportivos para hombre", rel("Men", "Active Shorts")),
        ("sweatpants for men", "pantalón de jogging para hombre", rel("Men", "Sweatpants", "Track Pants")),
        ("women's tunic", "túnica para mujer", rel("Women", "Tunics")),
        ("sneakers for women", "zapatillas urbanas para mujer", rel("Women", "Fashion Sneakers")),
        ("cargo pants for men", "pantalones cargo para hombre", rel("Men", "Cargo")),
        ("suit for men", "traje para hombre", rel("Men", "Suits")),
        ("undershirt for men", "camiseta interior para hombre", rel("Men", "Undershirts")),
        ("men's loafers", "mocasines para hombre", rel("Men", "Loafers & Slip-Ons")),
        ("baby bodysuit", "body para bebé", rel("Baby", "Bodysuits")),
        ("windbreaker jacket for men", "cortavientos para hombre", rel("Men", "Windbreakers")),
    ]


def api_get(api_url: str, path: str, **params) -> dict:
    url = f"{api_url}{path}?{urllib.parse.urlencode(params)}"
    with urllib.request.urlopen(url, timeout=180) as response:
        return json.load(response)


def evaluate_search(api_url: str, model: str, queries: list) -> dict:
    metrics = {}
    for lang, idx in (("EN", 0), ("ES", 1)):
        precisions, reciprocal_ranks = [], []
        for query in queries:
            results = api_get(
                api_url, "/search", q=query[idx], k=SEARCH_K, model=model, min_similarity=0
            )["results"]
            hits = [query[2](r["asin"]) for r in results]
            precisions.append(sum(hits) / SEARCH_K)
            reciprocal_ranks.append(next((1 / (i + 1) for i, h in enumerate(hits) if h), 0))
        metrics[lang] = (st.mean(precisions), st.mean(reciprocal_ranks))
    return metrics


def evaluate_recommend(api_url: str, model: str, paths: dict, sample: list[str]) -> dict:
    same_leaf, same_department, top1 = [], [], []
    for asin in sample:
        recs = api_get(
            api_url, f"/recommend/{asin}", k=RECOMMEND_K, model=model, min_similarity=0
        )["recommendations"]
        if not recs:
            continue
        source = paths[asin]
        for rec in recs:
            path = paths[rec["asin"]]
            in_department = len(path) > 1 and path[1] == source[1]
            same_department.append(in_department)
            same_leaf.append(in_department and path[-1] == source[-1])
        top1.append(recs[0]["similarity"])
    return {
        "leaf": st.mean(same_leaf),
        "department": st.mean(same_department),
        "top1": st.mean(top1),
    }


def evaluate_rerank(api_url: str, model: str, queries: list, paths: dict, sample: list[str],
                    weights: list[float]) -> list[dict]:
    """Relevancia y calidad media de los resultados, según el peso del reordenamiento."""
    rows = []
    for weight in [0.0] + weights:
        extra = {"rerank": "true", "rerank_weight": weight} if weight > 0 else {}
        search_precision, search_quality = [], []
        for query in queries:  # solo inglés: es el idioma del catálogo
            results = api_get(
                api_url, "/search", q=query[0], k=SEARCH_K, model=model, min_similarity=0, **extra
            )["results"]
            search_precision.append(sum(query[2](r["asin"]) for r in results) / SEARCH_K)
            search_quality.append(st.mean(r["quality"] for r in results))
        leaf_hits, rec_quality = [], []
        for asin in sample:
            recs = api_get(
                api_url, f"/recommend/{asin}", k=RECOMMEND_K, model=model, min_similarity=0, **extra
            )["recommendations"]
            source = paths[asin]
            for rec in recs:
                path = paths[rec["asin"]]
                leaf_hits.append(len(path) > 1 and path[1] == source[1] and path[-1] == source[-1])
            if recs:
                rec_quality.append(st.mean(r["quality"] for r in recs))
        rows.append(
            {
                "weight": weight,
                "search_precision": st.mean(search_precision),
                "search_quality": st.mean(search_quality),
                "recommend_leaf": st.mean(leaf_hits),
                "recommend_quality": st.mean(rec_quality),
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--api-url", default="http://localhost:8000")
    parser.add_argument("--models", nargs="+", default=["e5"])
    parser.add_argument("--sample", type=int, default=150, help="productos para recomendación")
    parser.add_argument(
        "--rerank-weights", nargs="+", type=float, default=None,
        help="pesos a probar para reordenar por calidad (ej. 0.02 0.05 0.1)",
    )
    args = parser.parse_args()

    paths = load_paths()
    queries = build_queries(paths)
    random.seed(SEED)
    sample = random.sample([a for a, p in paths.items() if len(p) > 1], args.sample)

    try:
        search = {m: evaluate_search(args.api_url, m, queries) for m in args.models}
        recommend = {m: evaluate_recommend(args.api_url, m, paths, sample) for m in args.models}
    except urllib.error.HTTPError as error:
        raise SystemExit(f"La API respondió {error.code}: {error.read().decode()[:200]}")
    except urllib.error.URLError as error:
        raise SystemExit(f"No se pudo conectar a {args.api_url}: {error.reason}")

    print(f"== BÚSQUEDA: {len(queries)} consultas por idioma, precisión@{SEARCH_K} y MRR ==")
    print(f"{'modelo':14}{'P@10 EN':>9}{'P@10 ES':>9}{'MRR EN':>8}{'MRR ES':>8}")
    for m, r in search.items():
        print(f"{m:14}{r['EN'][0]:9.3f}{r['ES'][0]:9.3f}{r['EN'][1]:8.3f}{r['ES'][1]:8.3f}")

    print(f"\n== RECOMENDACIÓN: {len(sample)} productos, top-{RECOMMEND_K} ==")
    print(f"{'modelo':14}{'misma hoja+dep':>16}{'mismo depto':>13}{'sim media top1':>16}")
    for m, r in recommend.items():
        print(f"{m:14}{r['leaf']:16.3f}{r['department']:13.3f}{r['top1']:16.3f}")

    if args.rerank_weights:
        model = args.models[0]
        try:
            rows = evaluate_rerank(args.api_url, model, queries, paths, sample, args.rerank_weights)
        except urllib.error.HTTPError as error:
            raise SystemExit(f"La API respondió {error.code}: {error.read().decode()[:200]}")
        print(f"\n== REORDENAR POR CALIDAD ({model}): relevancia y calidad media de lo devuelto ==")
        print(f"{'peso':>6}{'búsqueda P@10':>15}{'calidad':>9} |{'recom. misma hoja':>19}{'calidad':>9}")
        for r in rows:
            print(
                f"{r['weight']:6.2f}{r['search_precision']:15.3f}{r['search_quality']:9.3f} |"
                f"{r['recommend_leaf']:19.3f}{r['recommend_quality']:9.3f}"
            )


if __name__ == "__main__":
    main()
