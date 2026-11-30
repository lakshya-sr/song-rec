"""Measure how often a seed track retrieves other tracks from the same playlist."""
import json
from pathlib import Path

import joblib
import numpy as np

from recommender import SEED


def evaluate_playlists(catalog, embeddings, lookup, playlists, k_values=(5, 10, 20, 50)):
    """Evaluate embeddings against the same playlists, seeds, and random candidates."""
    k_values = list(k_values)
    max_k = min(max(k_values), len(catalog) - 1)
    catalog_indices = np.arange(len(catalog))
    rng = np.random.default_rng(SEED)
    scores = {
        label: {metric: [] for metric in
                ["mrr", *(f"{metric}@{k}" for metric in ("hit", "recall") for k in k_values)]}
        for label in (*embeddings, "random")
    }
    evaluated_count = 0

    for playlist in playlists:
        track_ids = (entry["track_uri"].split(":")[-1] for entry in playlist["tracks"])
        indices = list(dict.fromkeys(lookup[track_id] for track_id in track_ids if track_id in lookup))
        if len(indices) < 2:
            continue
        seed, *relevant = indices

        rankings = {"random": rng.choice(np.delete(catalog_indices, seed), size=max_k, replace=False)}
        for label, embedding in embeddings.items():
            distances = np.linalg.norm(embedding - embedding[seed], axis=1)
            distances[seed] = np.inf
            candidates = np.argpartition(distances, max_k)[:max_k]
            rankings[label] = candidates[np.argsort(distances[candidates])]

        for label, ranking in rankings.items():
            matches = np.isin(ranking, relevant, assume_unique=True)
            ranks = np.flatnonzero(matches)
            scores[label]["mrr"].append(1 / (ranks[0] + 1) if ranks.size else 0.0)
            for k in k_values:
                hits = int(matches[:k].sum())
                scores[label][f"hit@{k}"].append(float(hits > 0))
                scores[label][f"recall@{k}"].append(hits / len(relevant))
        evaluated_count += 1

    return {
        "playlists_evaluated": evaluated_count,
        "k_values": k_values,
        "scores": {
            label: {metric: float(np.mean(values)) if values else None
                    for metric, values in metrics.items()}
            for label, metrics in scores.items()
        },
    }


def evaluate_recommender(bundle_path="run/song_models.joblib", mpd_path="mpd.slice.0-999.json",
                         k_values=(5, 10, 20, 50)):
    """Evaluate a saved bundle. Use a separate playlist slice for held-out results."""
    bundle = joblib.load(bundle_path)
    playlists = json.loads(Path(mpd_path).read_text(encoding="utf-8"))["playlists"]
    report = evaluate_playlists(bundle["catalog"], {"model": bundle["embedding"]},
                                bundle["lookup"], playlists, k_values)
    summary = {
        "playlists_evaluated": report["playlists_evaluated"],
        "k_values": report["k_values"],
        "model": report["scores"]["model"],
        "random_baseline": report["scores"]["random"],
    }
    output = json.dumps(summary, indent=2)
    print(output)
    Path("run/mpd_evaluation_results.json").write_text(output, encoding="utf-8")
    return summary


if __name__ == "__main__":
    evaluate_recommender()
