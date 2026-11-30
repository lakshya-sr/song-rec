"""Read pipeline diagnostics and inspect requests against the serving bundle."""
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from recommender import COLLABORATIVE_DIM, recommend

PIPELINE_DIR = Path("run/visualizations")


def elapsed_ms(start):
    return round((perf_counter() - start) * 1000, 3)


def recommend_trace(bundle, track_id, k, clean_only, *, genre="any", language="any"):
    """Report the seed, the vectors read from the bundle, and the real ranking."""
    start = perf_counter()
    try:
        seed_index = bundle["lookup"][track_id]
    except KeyError:
        raise ValueError("Unknown track_id. Use search to find a catalog track.") from None
    catalog = bundle["catalog"]
    seed = json.loads(catalog.iloc[seed_index].to_json())
    stages = [{
        "name": "Look up seed",
        "elapsed_ms": elapsed_ms(start),
        "output": {"catalog_row": seed_index, "track": seed},
    }]

    start = perf_counter()
    vector = bundle["embedding"][seed_index]
    projection = bundle.get("projection")
    if projection is not None:
        acoustic_dims = int(projection[-1].n_components_)
    else:
        acoustic_dims = vector.size - COLLABORATIVE_DIM if bundle.get("has_cf") else vector.size
    acoustic = vector[:acoustic_dims]
    collaborative = vector[acoustic_dims:]
    stages.append({
        "name": "Read precomputed embedding",
        "elapsed_ms": elapsed_ms(start),
        "output": {
            "dimensions": int(vector.size),
            "dtype": str(vector.dtype),
            "l2_norm": float(np.linalg.norm(vector)),
            "audio_block": acoustic.tolist(),
            "playlist_block": collaborative.tolist(),
            "audio_squared_norm": float(np.dot(acoustic, acoustic)),
            "playlist_squared_norm": float(np.dot(collaborative, collaborative)),
        },
    })

    start = perf_counter()
    recommendations = recommend(bundle, track_id, k, clean_only, genre=genre, language=language)
    stages.append({
        "name": "Rank and serialize recommendations",
        "elapsed_ms": elapsed_ms(start),
        "output": {
            "ranker": "track_cooccurrence" if "track_neighbors" in bundle else "embedding",
            "catalog_size": len(catalog),
            "clean_only": clean_only,
            "genre": genre,
            "language": language,
            "requested_count": k,
            "returned_count": len(recommendations),
            "recommendations": recommendations,
        },
    })
    return {"track_id": track_id, "stages": stages}


def read_pipeline():
    """Read the most recent report from the dashboard generator."""
    return json.loads((PIPELINE_DIR / "diagnostics.json").read_text(encoding="utf-8"))
