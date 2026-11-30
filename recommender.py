"""Train a hybrid song recommender and rank its nearest catalog tracks."""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import svds
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from catalog_filters import CatalogFilters
from playlist_neighbors import contextual_score, fit_track_neighbors, track_similarity

SEED = 42
AUDIO_VARIANCE = .90
COLLABORATIVE_DIM = 32
COLLABORATIVE_WEIGHT = .60
AUDIO = [
    "danceability", "energy", "loudness", "speechiness", "acousticness",
    "instrumentalness", "liveness", "valence", "tempo", "mode",
]
IDENTITY = ["track_id", "track_name", "artists", "track_genre"]


def load_catalog(path):
    """Read the CSV or its original ZIP and retain one row per track ID."""
    raw = pd.read_csv(path)
    data = raw.dropna(subset=IDENTITY).copy()
    # Preserve every available genre tag for each ID before deduplication.
    genres = data.groupby("track_id")["track_genre"].agg(lambda g: "|".join(sorted(set(g))))
    data = data.drop_duplicates("track_id").reset_index(drop=True)
    data["track_genre"] = data["track_id"].map(genres)
    audit = {
        "raw_rows": len(raw), "tracks": len(data),
        "missing_required_rows": len(raw) - int(raw[IDENTITY].notna().all(axis=1).sum()),
        "repeated_id_rows": int(raw[raw[IDENTITY].notna().all(axis=1)].duplicated("track_id").sum()),
        "genre_count": int(raw.track_genre.nunique()),
        "missing_by_column": raw.isna().sum().to_dict(),
    }
    return data, audit


def features(data):
    """Engineer duration, instrumentation, tempo, and harmony for acoustic PCA."""
    x = data[AUDIO].drop(columns=["instrumentalness", "tempo"]).copy()
    duration_min = data.duration_ms / 60000
    x["log_duration_min"] = np.log1p(duration_min.where(duration_min >= 0))

    instrumentalness = data.instrumentalness
    x["sqrt_instrumentalness"] = np.sqrt(instrumentalness.where(instrumentalness.between(0, 1)))

    tempo = data.tempo.where((data.tempo > 0) & np.isfinite(data.tempo))
    tempo_angle = 2 * np.pi * (np.log2(tempo) - np.log2(60))
    x["tempo_octave_sin"] = np.sin(tempo_angle)
    x["tempo_octave_cos"] = np.cos(tempo_angle)

    if "key" in data:
        key = pd.to_numeric(data.key, errors="coerce")
        key = key.where(key.isin(range(12)))
        fifths_angle = (2 * np.pi / 12) * ((7 * key) % 12)
        x["key_fifths_sin"] = np.sin(fifths_angle)
        x["key_fifths_cos"] = np.cos(fifths_angle)
    return x.replace([np.inf, -np.inf], np.nan)


def explore(data, x, out):
    """Export descriptive statistics and exploratory data analysis charts."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    summary = x.describe().T
    summary["median"] = x.median()
    summary["variance"] = x.var()
    summary["skew"] = x.skew()
    summary.to_csv(out / "descriptive_statistics.csv")
    correlations = x.corr()
    correlations.to_csv(out / "correlations.csv")

    fig, ax = plt.subplots(2, 2, figsize=(12, 9), layout="constrained")
    ax[0, 0].hist(x["danceability"], bins=25, alpha=0.7, label="Danceability", color="#235789")
    ax[0, 0].hist(x["energy"], bins=25, alpha=0.7, label="Energy", color="#e7298a")
    ax[0, 0].set(title="Audio Feature Distributions", xlabel="Value (0.0 to 1.0)", ylabel="Tracks")
    ax[0, 0].legend()

    pca_pipe = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), PCA())
    pca_pipe.fit(x)
    cumsum = np.cumsum(pca_pipe[-1].explained_variance_ratio_) * 100
    target = AUDIO_VARIANCE * 100
    kept = int(np.searchsorted(cumsum, target, side="right") + 1)
    ax[0, 1].plot(range(1, len(cumsum) + 1), cumsum, marker="o", color="#1b9e77", linewidth=2, label="Cumulative Variance")
    ax[0, 1].axhline(target, color="#e7298a", linestyle="--", label=f"{target:.0f}% Variance Target")
    ax[0, 1].axvline(kept, color="#7570b3", linestyle=":", label=f"Cutoff (k={kept})")
    ax[0, 1].set_title("PCA Scree Plot (Explained Variance)")
    ax[0, 1].set_xlabel("Principal Component Index")
    ax[0, 1].set_ylabel("Cumulative Variance (%)")
    ax[0, 1].legend(loc="lower right")

    sample = x.sample(min(len(x), 3500), random_state=SEED)
    ax[1, 0].scatter(sample.energy, sample.loudness, alpha=.22, s=8, color="#2b5c8f")
    ax[1, 0].set(title="Energy and Loudness (r = 0.76)", xlabel="Energy", ylabel="Loudness (dB)")

    feature_labels = [name.replace("_", " ") for name in correlations.columns]
    im = ax[1, 1].imshow(correlations, cmap="RdBu_r", vmin=-1, vmax=1)
    ax[1, 1].set_xticks(range(len(feature_labels)), feature_labels, rotation=45, ha="right", fontsize=8)
    ax[1, 1].set_yticks(range(len(feature_labels)), feature_labels, fontsize=8)
    ax[1, 1].set_title("Predictor Correlation Heatmap")
    fig.colorbar(im, ax=ax[1, 1], shrink=.75)

    fig.savefig(out / "exploration.png", dpi=150)
    plt.close(fig)


def pipeline(model, *steps):
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), *steps, model)


def fit_audio(x):
    """Fit the acoustic projection on the training catalog rows."""
    train, test = train_test_split(np.arange(len(x)), test_size=.2, random_state=SEED)
    space = pipeline(PCA(n_components=AUDIO_VARIANCE, svd_solver="full"))
    space.fit(x.iloc[train])
    return space, train, test


def playlist_matrix(playlists):
    """Build a sparse matrix of playlist–track occurrence counts."""
    track_columns = {}
    rows, columns = [], []
    for index, playlist in enumerate(playlists):
        for track in playlist.get("tracks", []):
            track_id = track.get("track_uri", "").split(":")[-1]
            if track_id:
                rows.append(index)
                columns.append(track_columns.setdefault(track_id, len(track_columns)))
    matrix = csr_matrix((np.ones(len(rows)), (rows, columns)),
                        shape=(len(playlists), len(track_columns)))
    return matrix, track_columns


def fit_collaborative(matrix, track_columns, lookup):
    """Fit playlist factors and align them with catalog row indices."""
    if min(matrix.shape) <= COLLABORATIVE_DIM:
        return None, np.array([]), 0

    _, singular_values, factors = svds(matrix, k=COLLABORATIVE_DIM)
    collaborative = np.zeros((len(lookup), COLLABORATIVE_DIM), dtype=np.float32)
    normalized_factors = normalize_rows(factors.T * singular_values)
    matched = 0
    for track_id, column in track_columns.items():
        if track_id in lookup:
            collaborative[lookup[track_id]] = normalized_factors[column]
            matched += 1
    return collaborative if matched else None, singular_values, matched


def normalize_rows(values):
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return values / norms


def fuse_embeddings(audio, collaborative=None):
    """Weight the acoustic and playlist blocks and normalize the final rows."""
    embedding = normalize_rows(audio)
    if collaborative is not None:
        weight = COLLABORATIVE_WEIGHT
        embedding = np.hstack([np.sqrt(1 - weight) * embedding, np.sqrt(weight) * collaborative])
    return normalize_rows(embedding).astype(np.float32)


def nearest(catalog, embedding, seed, k, clean_only, *, eligible_mask=None, priorities=None, cooccurrence=None):
    """Rank eligible tracks from the embedding and any enabled catalog signals."""
    valid = np.arange(len(catalog)) != seed
    if clean_only:
        valid &= catalog.explicit.eq(False).to_numpy()
    if eligible_mask is not None:
        valid &= eligible_mask
    eligible = np.flatnonzero(valid)
    distances = np.linalg.norm(embedding[eligible] - embedding[seed], axis=1)
    track_ids = catalog.track_id.to_numpy()[eligible]
    eligible_priorities = priorities[eligible] if priorities is not None else None
    if cooccurrence is not None:
        score = contextual_score(-.5 * distances ** 2, eligible_priorities, cooccurrence[eligible])
        keys = (track_ids, -score)
    else:
        keys = (track_ids, distances)
        if eligible_priorities is not None:
            keys += (eligible_priorities,)
    order = np.lexsort(keys)[:k]
    return eligible[order], distances[order]


def recommend(bundle, track_id, k=10, clean_only=False, *, genre="any", language="any"):
    """Return catalog neighbors with optional genre preferences and language constraints."""
    catalog = bundle["catalog"]
    if track_id not in bundle["lookup"]:
        raise ValueError("Unknown track_id. Use search to find a catalog track.")
    if not 1 <= k <= 50:
        raise ValueError("k must be between 1 and 50.")
    seed = bundle["lookup"][track_id]
    eligible, priorities = None, None
    if (genre, language) != ("any", "any"):
        filters = bundle.get("catalog_filters") or CatalogFilters(catalog)
        eligible, priorities = filters.selection(seed, genre, language)
    graph = bundle.get("track_neighbors")
    cooccurrence = track_similarity(graph, seed) if graph is not None else None
    picks, distances = nearest(catalog, bundle["embedding"], seed, k, clean_only,
                               eligible_mask=eligible, priorities=priorities, cooccurrence=cooccurrence)
    rows = catalog.iloc[picks].copy()
    rows["audio_distance"] = np.round(distances, 4)
    return json.loads(rows.to_json(orient="records"))


def genre_precision(data, test, embedding, k=10):
    """Measure shared genre tags for nearest and random tracks on the same holdout."""
    holdout = data.iloc[test].reset_index(drop=True)
    tags = [set(value.split("|")) for value in holdout.track_genre]
    holdout_space = embedding[test]
    rng = np.random.default_rng(SEED)
    nearby, random_scores = [], []
    for seed in rng.choice(len(test), size=min(250, len(test)), replace=False):
        picks, _ = nearest(holdout, holdout_space, seed, k, False)
        control = rng.choice(np.delete(np.arange(len(test)), seed), k, replace=False)
        nearby.append(np.mean([bool(tags[seed] & tags[i]) for i in picks]))
        random_scores.append(np.mean([bool(tags[seed] & tags[i]) for i in control]))
    return float(np.mean(nearby)), float(np.mean(random_scores))


def train_project(dataset, out, playlists_path=None, *, track_cooccurrence=False):
    """Create the model bundle and reproducible recommendation analysis outputs."""
    out.mkdir(parents=True, exist_ok=True)
    data, audit = load_catalog(dataset)
    x = features(data)
    explore(data, x, out)

    space, train, test = fit_audio(x)
    audio_embedding = space.transform(x)

    lookup = {tid: i for i, tid in enumerate(data.track_id)}
    collaborative = None
    graph = None
    results = {}

    if playlists_path and Path(playlists_path).is_file():
        try:
            with open(playlists_path) as pf:
                mpd_data = json.load(pf)
            playlists = mpd_data.get("playlists", [])
            matrix, track_columns = playlist_matrix(playlists)
            if track_cooccurrence:
                graph = fit_track_neighbors(matrix, track_columns, lookup)
            collaborative, singular_values, matched = fit_collaborative(matrix, track_columns, lookup)
            if singular_values.size:
                results["cf_playlists"] = len(playlists)
                results["cf_tracks_matched"] = matched
        except Exception as e:
            print(f"Warning: Failed to process playlists: {e}")

    if track_cooccurrence and graph is None:
        raise ValueError("Track co-occurrence requires a playlist file with tracks found in the catalog.")

    embedding = fuse_embeddings(audio_embedding, collaborative)
    nearby, random_scores = genre_precision(data, test, embedding, k=min(10, len(test) - 1))

    catalog = data[IDENTITY + ["explicit"]].copy()
    bundle = {
        "catalog": catalog, "embedding": embedding,
        "lookup": lookup,
        "projection": space,
        "has_cf": collaborative is not None,
    }
    if graph is not None:
        bundle["track_neighbors"] = graph
        results["track_cooccurrence"] = True
    joblib.dump(bundle, out / "song_models.joblib", compress=3)

    results.update(
        audit=audit, train=len(train), test=len(test),
        pca_components=int(space[-1].n_components_),
        pca_variance=float(space[-1].explained_variance_ratio_.sum()),
        genre_precision_at_10=nearby,
        random_genre_precision_at_10=random_scores,
        example=recommend(bundle, catalog.track_id.iat[0], 5),
    )
    (out / "results.json").write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))
