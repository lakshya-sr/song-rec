"""
Evaluate song recommendation quality using real user playlists from Spotify MPD.
Task: Given seed tracks from a playlist that exist in the catalog, how well does the
PCA content-based recommender rank the held-out tracks that users actually placed in the same playlist?
"""
import json
import numpy as np
import pandas as pd
import joblib

def evaluate_recommender(bundle_path="run/song_models.joblib", mpd_path="mpd.slice.0-999.json", k_values=[5, 10, 20, 50]):
    print("Loading model bundle...")
    bundle = joblib.load(bundle_path)
    catalog = bundle["catalog"]
    embedding = bundle["embedding"]
    lookup = bundle["lookup"]
    catalog_ids = set(lookup.keys())
    catalog_indices = np.arange(len(catalog))
    
    print("Loading MPD playlist slice...")
    with open(mpd_path) as f:
        mpd = json.load(f)
    
    playlists = mpd["playlists"]
    
    # Filter playlists with at least 2 catalog tracks
    valid_playlists = []
    for p in playlists:
        tids = [t["track_uri"].split(":")[-1] for t in p["tracks"]]
        cat_tids = [tid for tid in tids if tid in catalog_ids]
        # deduplicate preserving order
        seen = set()
        deduped = []
        for tid in cat_tids:
            if tid not in seen:
                seen.add(tid)
                deduped.append(tid)
        if len(deduped) >= 2:
            valid_playlists.append({
                "pid": p["pid"],
                "name": p.get("name", "Untitled"),
                "tracks": deduped
            })
    
    print(f"Total playlists analyzed with >= 2 catalog tracks: {len(valid_playlists)}")
    
    # We will test leave-one-out or split evaluation:
    # For each playlist, pick a seed track. The remaining catalog tracks in that playlist are "relevant items" (ground truth).
    # We rank candidates by PCA distance and compare against a Random Recommender baseline.
    
    rng = np.random.default_rng(42)
    
    max_k = max(k_values)
    
    results = {
        "model": {f"recall@{k}": [] for k in k_values},
        "model_hit": {f"hit@{k}": [] for k in k_values},
        "model_mrr": [],
        "random": {f"recall@{k}": [] for k in k_values},
        "random_hit": {f"hit@{k}": [] for k in k_values},
        "random_mrr": []
    }
    
    evaluated_count = 0
    
    for item in valid_playlists:
        tracks = item["tracks"]
        # Seed track is first track (or random track), target tracks are the rest
        seed_tid = tracks[0]
        target_tids = set(tracks[1:])
        target_indices = {lookup[tid] for tid in target_tids}
        
        seed_idx = lookup[seed_tid]
        
        # 1. Model Ranking (PCA Euclidean distance)
        dist = np.linalg.norm(embedding - embedding[seed_idx], axis=1)
        # mask seed
        dist[seed_idx] = np.inf
        # top max_k picks
        # Use argpartition for efficiency on the 89k catalog
        candidate_indices = np.argpartition(dist, max_k)[:max_k]
        top_sorted = candidate_indices[np.argsort(dist[candidate_indices])]
        
        # 2. Random Baseline Ranking
        rand_picks = rng.choice(np.delete(catalog_indices, seed_idx), size=max_k, replace=False)
        
        # Compute metrics
        num_relevant = len(target_indices)
        
        # Model metrics
        first_rel_rank = None
        for rank_idx, idx in enumerate(top_sorted):
            if idx in target_indices:
                if first_rel_rank is None:
                    first_rel_rank = rank_idx + 1
                    
        results["model_mrr"].append(1.0 / first_rel_rank if first_rel_rank is not None else 0.0)
        
        for k in k_values:
            hits = sum(1 for idx in top_sorted[:k] if idx in target_indices)
            results["model"][f"recall@{k}"].append(hits / num_relevant)
            results["model_hit"][f"hit@{k}"].append(1.0 if hits > 0 else 0.0)
            
        # Random metrics
        first_rand_rank = None
        for rank_idx, idx in enumerate(rand_picks):
            if idx in target_indices:
                if first_rand_rank is None:
                    first_rand_rank = rank_idx + 1
                    
        results["random_mrr"].append(1.0 / first_rand_rank if first_rand_rank is not None else 0.0)
        
        for k in k_values:
            hits = sum(1 for idx in rand_picks[:k] if idx in target_indices)
            results["random"][f"recall@{k}"].append(hits / num_relevant)
            results["random_hit"][f"hit@{k}"].append(1.0 if hits > 0 else 0.0)
            
        evaluated_count += 1
        
    summary = {
        "playlists_evaluated": evaluated_count,
        "k_values": k_values,
        "model": {
            "mrr": float(np.mean(results["model_mrr"])),
            **{k: float(np.mean(v)) for k, v in results["model"].items()},
            **{k: float(np.mean(v)) for k, v in results["model_hit"].items()},
        },
        "random_baseline": {
            "mrr": float(np.mean(results["random_mrr"])),
            **{k: float(np.mean(v)) for k, v in results["random"].items()},
            **{k: float(np.mean(v)) for k, v in results["random_hit"].items()},
        }
    }
    
    print("\n" + "="*50)
    print("EVALUATION SUMMARY ON SPOTIFY PLAYLIST DATASET (MPD)")
    print("="*50)
    print(json.dumps(summary, indent=2))
    
    with open("run/mpd_evaluation_results.json", "w") as f:
        json.dump(summary, f, indent=2)
        
    return summary

if __name__ == "__main__":
    evaluate_recommender()
