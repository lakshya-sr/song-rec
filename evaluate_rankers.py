"""Compare experimental recommendation rankers on disjoint Spotify playlist folds."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.model_selection import KFold

from catalog_filters import CatalogFilters
from playlist_neighbors import (
    REGIONAL_PRIORITY, contextual_score, fit_track_neighbors, normalized_memberships, track_similarity,
)
from recommender import (
    SEED, features, fit_audio, fit_collaborative, fuse_embeddings, load_catalog, playlist_matrix,
)

CUTOFF = 50
BASELINE = "Current app"
ARTIST_MATCH_BONUS = .5
ARTIST_GRAPH_BONUS = .4
POPULARITY_BONUS = .25


def artist_name(value):
    return " ".join(value.casefold().split())


def artist_matrix(playlists):
    """Build one playlist membership per artist, regardless of the track count."""
    lookup = {}
    rows, columns = [], []
    for row, playlist in enumerate(playlists):
        names = dict.fromkeys(artist_name(track.get("artist_name", "")) for track in playlist["tracks"])
        for name in names:
            if name:
                rows.append(row)
                columns.append(lookup.setdefault(name, len(lookup)))
    matrix = csr_matrix((np.ones(len(rows)), (rows, columns)), shape=(len(playlists), len(lookup)))
    return matrix, lookup


def item_similarity(matrix, column):
    if column < 0:
        return np.zeros(matrix.shape[1])
    return (matrix.T @ matrix[:, column]).toarray().ravel()


def top_indices(score, track_ids, limit):
    """Preserve track-ID tie breaking, including ties at the cutoff."""
    top = np.argpartition(-score, limit - 1)[:limit]
    minimum = score[top].min()
    better = top[score[top] > minimum]
    tied = np.flatnonzero(score == minimum)
    tie_order = np.argsort(track_ids[tied])[:limit - len(better)]
    selected = np.r_[better, tied[tie_order]]
    return selected[np.lexsort((track_ids[selected], -score[selected]))]


def measure(score, seed, track_ids, targets, shared_artist):
    score[seed] = -np.inf
    ranking = top_indices(score, track_ids, min(CUTOFF, len(score) - 1))
    hits = np.isin(ranking, targets, assume_unique=True)
    positions = np.flatnonzero(hits)
    return [
        float(hits[:10].any()),
        float(hits[:10].sum() / len(targets)),
        float(hits.sum() / len(targets)),
        1.0 / (positions[0] + 1) if positions.size else 0.0,
        float(shared_artist[ranking[:10]].mean()),
    ]


def evaluate_fold(data, lookup, filters, projection, credits, artist_tracks, popularity,
                  training_playlists, test_playlists):
    tracks, track_columns = playlist_matrix(training_playlists)
    collaborative, _, _ = fit_collaborative(tracks, track_columns, lookup)
    embedding = fuse_embeddings(projection, collaborative)
    minus_half_norm = -.5 * np.einsum("ij,ij->i", embedding, embedding)
    playlist_columns = np.array([track_columns.get(tid, -1) for tid in data.track_id])
    track_graph = fit_track_neighbors(tracks, track_columns, lookup)
    artists, artist_columns = artist_matrix(training_playlists)
    weighted_artists = normalized_memberships(artists)
    lead_columns = np.array([artist_columns.get(names[0], -1) for names in credits])
    track_ids = data.track_id.to_numpy()
    coverage = []
    scores = defaultdict(list)

    for playlist in test_playlists:
        ids = (track["track_uri"].split(":")[-1] for track in playlist["tracks"])
        indices = list(dict.fromkeys(lookup[track_id] for track_id in ids if track_id in lookup))
        if len(indices) < 2:
            continue
        seed, *targets = indices
        coverage.append([
            float(playlist_columns[seed] >= 0),
            float(lead_columns[seed] >= 0),
            float((playlist_columns[targets] >= 0).mean()),
        ])

        base = embedding @ embedding[seed] + minus_half_norm
        _, priority = filters.selection(seed, "auto", "any")
        genre_score = contextual_score(base, priority)
        direct = track_similarity(track_graph, seed) if track_graph is not None else None
        track_score = contextual_score(base, priority, direct)
        artist_cosine = np.r_[item_similarity(weighted_artists, lead_columns[seed]), 0.]
        artist_graph_score = ARTIST_GRAPH_BONUS * artist_cosine[lead_columns]
        shared_artist = np.zeros(len(data), dtype=bool)
        for name in credits[seed]:
            shared_artist[artist_tracks[name]] = True
        artist_graph_score[shared_artist] = 0
        artist_match_score = ARTIST_MATCH_BONUS * shared_artist
        popular_score = POPULARITY_BONUS * popularity

        variants = {
            "Embedding alone": base.copy(),
            BASELINE: base - REGIONAL_PRIORITY * priority,
            "Soft genre preference": genre_score.copy(),
            "Track co-occurrence": track_score,
            "Artist match": genre_score + artist_match_score,
            "Artist co-occurrence": genre_score + artist_graph_score,
            "Track and artist context": track_score + artist_graph_score + artist_match_score,
            "Popularity prior": genre_score + popular_score,
            "Track, artist and popularity": track_score + artist_graph_score + artist_match_score + popular_score,
        }
        for name, score in variants.items():
            scores[name].append(measure(score, seed, track_ids, targets, shared_artist))

    return scores, coverage


def evaluate(dataset, playlist_file, folds):
    catalog, _ = load_catalog(dataset)
    playlists = json.loads(playlist_file.read_text(encoding="utf-8"))["playlists"]
    # Keep the first record for each PID so repeated playlist records stay out of other folds.
    by_id = {}
    for index, playlist in enumerate(playlists):
        key = ("pid", playlist["pid"]) if playlist.get("pid") is not None else ("row", index)
        by_id.setdefault(key, playlist)
    playlists = list(by_id.values())

    lookup = {tid: index for index, tid in enumerate(catalog.track_id)}
    filters = CatalogFilters(catalog)
    x = features(catalog)
    audio, _, _ = fit_audio(x)
    projection = audio.transform(x)
    credits = [tuple(dict.fromkeys(artist_name(name) for name in artists.split(";"))) for artists in catalog.artists]
    artist_tracks = defaultdict(list)
    for index, names in enumerate(credits):
        for name in names:
            artist_tracks[name].append(index)
    popularity = catalog.popularity.fillna(0).to_numpy() / 100
    fold_results = KFold(n_splits=folds, shuffle=True, random_state=SEED)
    metrics = ("hit@10", "recall@10", "recall@50", "mrr@50", "shared_artist@10")
    coverage_fields = ("seed_track_in_training", "seed_artist_in_training", "mean_target_tracks_in_training")
    overall_scores = defaultdict(list)
    overall_coverage = []
    summaries = []

    for number, (train, test) in enumerate(fold_results.split(playlists), 1):
        scores, coverage = evaluate_fold(
            catalog, lookup, filters, projection, credits, artist_tracks, popularity,
            [playlists[i] for i in train], [playlists[i] for i in test],
        )
        for name, values in scores.items():
            overall_scores[name].extend(values)
        overall_coverage.extend(coverage)
        summaries.append({
            "fold": number,
            "eligible_playlists": len(coverage),
            "hit_at_10": {name: float(np.mean(values, axis=0)[0]) for name, values in scores.items()},
        })
        print(f"Fold {number}/{folds} scored {len(coverage):,} eligible playlists.", flush=True)

    if not overall_coverage:
        raise ValueError("None of the test playlists has at least two distinct catalog tracks.")
    return {
        "sources": {"catalog": dataset.name, "playlists": playlist_file.name},
        "audio_feature_columns": list(x.columns),
        "catalog_tracks": len(catalog),
        "playlists": len(playlists),
        "eligible_playlists": len(overall_coverage),
        "ranks": {
            name: dict(zip(metrics, np.mean(values, axis=0).tolist()))
            for name, values in overall_scores.items()
        },
        "coverage": dict(zip(coverage_fields, np.mean(overall_coverage, axis=0).tolist())),
        "folds": summaries,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("dataset.csv"))
    parser.add_argument("--playlists", type=Path, default=Path("mpd.slice.0-999.json"))
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--out", type=Path, default=Path("run/ranker_evaluation.json"))
    args = parser.parse_args()
    report = evaluate(args.dataset, args.playlists, args.folds)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Results written to {args.out}.")


if __name__ == "__main__":
    main()
