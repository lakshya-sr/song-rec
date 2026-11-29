"""Train, evaluate, and serve a hybrid song recommender system."""
import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import svds
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SEED = 42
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
    """Keep audio predictors and derive duration in minutes and rhythmic drive."""
    x = data[AUDIO].copy()
    x["duration_min"] = data.duration_ms / 60000
    x["rhythmic_drive"] = x.danceability * x.energy
    return x.replace([np.inf, -np.inf], np.nan)


def explore(data, x, out):
    """Export descriptive statistics and exploratory data analysis charts."""
    summary = x.describe().T
    summary["median"] = x.median()
    summary["variance"] = x.var()
    summary["skew"] = x.skew()
    summary.to_csv(out / "descriptive_statistics.csv")
    x.corr().to_csv(out / "correlations.csv")

    fig, ax = plt.subplots(2, 2, figsize=(12, 9), layout="constrained")
    ax[0, 0].hist(x["danceability"], bins=25, alpha=0.7, label="Danceability", color="#235789")
    ax[0, 0].hist(x["energy"], bins=25, alpha=0.7, label="Energy", color="#e7298a")
    ax[0, 0].set(title="Audio Feature Distributions", xlabel="Value (0.0 to 1.0)", ylabel="Tracks")
    ax[0, 0].legend()

    pca_pipe = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), PCA())
    pca_pipe.fit(x)
    cumsum = np.cumsum(pca_pipe[-1].explained_variance_ratio_) * 100
    ax[0, 1].plot(range(1, len(cumsum) + 1), cumsum, marker="o", color="#1b9e77", linewidth=2, label="Cumulative Variance")
    ax[0, 1].axhline(90, color="#e7298a", linestyle="--", label="90% Information Threshold")
    ax[0, 1].axvline(8, color="#7570b3", linestyle=":", label="Cutoff (k=8)")
    ax[0, 1].set_title("PCA Scree Plot (Explained Variance)")
    ax[0, 1].set_xlabel("Principal Component Index")
    ax[0, 1].set_ylabel("Cumulative Variance (%)")
    ax[0, 1].legend(loc="lower right")

    sample = x.sample(min(len(x), 3500), random_state=SEED)
    ax[1, 0].scatter(sample.energy, sample.loudness, alpha=.22, s=8, color="#2b5c8f")
    ax[1, 0].set(title="Energy and Loudness (r = 0.76)", xlabel="Energy", ylabel="Loudness (dB)")

    cols = ["danceability", "energy", "loudness", "speechiness", "acousticness", "valence", "duration_min"]
    im = ax[1, 1].imshow(x[cols].corr(), cmap="RdBu_r", vmin=-1, vmax=1)
    ax[1, 1].set_xticks(range(len(cols)), cols, rotation=35, ha="right")
    ax[1, 1].set_yticks(range(len(cols)), cols)
    ax[1, 1].set_title("Predictor Correlation Heatmap")
    fig.colorbar(im, ax=ax[1, 1], shrink=.75)

    fig.savefig(out / "exploration.png", dpi=150)
    plt.close(fig)


def pipeline(model, *steps):
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), *steps, model)


def nearest(catalog, embedding, seed, k, clean_only):
    """Rank by Euclidean proximity in the hybrid feature space."""
    distance = np.linalg.norm(embedding - embedding[seed], axis=1)
    valid = np.arange(len(catalog)) != seed
    if clean_only:
        valid &= catalog.explicit.eq(False).to_numpy()
    eligible = np.flatnonzero(valid)
    order = np.lexsort((catalog.track_id.to_numpy()[eligible], distance[eligible]))
    picks = eligible[order[:k]]
    return picks, distance[picks]


def recommend(bundle, track_id, k=10, clean_only=False):
    """Return catalog neighbors ranked by hybrid acoustic and collaborative similarity."""
    catalog = bundle["catalog"]
    if track_id not in bundle["lookup"]:
        raise ValueError("Unknown track_id. Use search to find a catalog track.")
    if not 1 <= k <= 50:
        raise ValueError("k must be between 1 and 50.")
    picks, distances = nearest(catalog, bundle["embedding"], bundle["lookup"][track_id], k, clean_only)
    rows = catalog.iloc[picks].copy()
    rows["audio_distance"] = np.round(distances, 4)
    return json.loads(rows.to_json(orient="records"))


def train_project(dataset, out, playlists_path=None):
    """Create the model bundle and reproducible recommendation analysis outputs."""
    out.mkdir(parents=True, exist_ok=True)
    data, audit = load_catalog(dataset)
    x = features(data)
    explore(data, x, out)

    train, test = train_test_split(np.arange(len(data)), test_size=.2, random_state=SEED)
    space = pipeline(PCA(n_components=.90, svd_solver="full"))
    space.fit(x.iloc[train])
    audio_embedding = space.transform(x)

    lookup = {tid: i for i, tid in enumerate(data.track_id)}
    
    # Collaborative filtering item embeddings from user playlist preferences
    cf_dim = 32
    cf_embedding = np.zeros((len(data), cf_dim), dtype=np.float32)
    has_cf = False
    results = {}
    
    if playlists_path and Path(playlists_path).is_file():
        try:
            with open(playlists_path) as pf:
                mpd_data = json.load(pf)
            plist_list = mpd_data.get("playlists", [])
            track_to_idx = {}
            row_ind, col_ind, cf_vals = [], [], []
            for p_idx, p in enumerate(plist_list):
                for t in p.get("tracks", []):
                    tid = t.get("track_uri", "").split(":")[-1]
                    if not tid:
                        continue
                    if tid not in track_to_idx:
                        track_to_idx[tid] = len(track_to_idx)
                    row_ind.append(p_idx)
                    col_ind.append(track_to_idx[tid])
                    cf_vals.append(1.0)
            
            if len(track_to_idx) > cf_dim and len(plist_list) > cf_dim:
                R = csr_matrix((cf_vals, (row_ind, col_ind)), shape=(len(plist_list), len(track_to_idx)))
                _, s, vt = svds(R, k=cf_dim)
                raw_cf = vt.T * s
                cf_norms = np.linalg.norm(raw_cf, axis=1, keepdims=True)
                cf_norms[cf_norms == 0] = 1.0
                norm_cf = raw_cf / cf_norms
                
                matched = 0
                for tid, t_idx in track_to_idx.items():
                    if tid in lookup:
                        cf_embedding[lookup[tid]] = norm_cf[t_idx]
                        matched += 1
                has_cf = matched > 0
                results["cf_playlists"] = len(plist_list)
                results["cf_tracks_matched"] = matched
        except Exception as e:
            print(f"Warning: Failed to process playlists: {e}")

    # Combine audio info and user preference signals into hybrid embedding
    audio_norms = np.linalg.norm(audio_embedding, axis=1, keepdims=True)
    audio_norms[audio_norms == 0] = 1.0
    norm_audio = audio_embedding / audio_norms

    if has_cf:
        alpha = 0.6  # 60% collaborative user preference, 40% acoustic content
        embedding = np.hstack([np.sqrt(1 - alpha) * norm_audio, np.sqrt(alpha) * cf_embedding])
    else:
        embedding = norm_audio

    emb_norms = np.linalg.norm(embedding, axis=1, keepdims=True)
    emb_norms[emb_norms == 0] = 1.0
    embedding = (embedding / emb_norms).astype(np.float32)

    # Assess catalog proximity on unseen seeds and candidates only
    holdout = data.iloc[test].reset_index(drop=True)
    tags = [set(s.split("|")) for s in holdout.track_genre]
    holdout_space = embedding[test]
    rng = np.random.default_rng(SEED)
    nearby, random_scores = [], []
    for seed in rng.choice(len(test), size=250, replace=False):
        picks, _ = nearest(holdout, holdout_space, seed, 10, False)
        control = rng.choice(np.delete(np.arange(len(test)), seed), 10, replace=False)
        nearby.append(np.mean([bool(tags[seed] & tags[i]) for i in picks]))
        random_scores.append(np.mean([bool(tags[seed] & tags[i]) for i in control]))

    catalog = data[IDENTITY + ["explicit"]].copy()
    bundle = {
        "catalog": catalog, "embedding": embedding,
        "lookup": lookup,
        "projection": space,
        "has_cf": has_cf,
    }
    joblib.dump(bundle, out / "song_models.joblib", compress=3)

    results.update(
        audit=audit, train=len(train), test=len(test),
        pca_components=int(space[-1].n_components_),
        pca_variance=float(space[-1].explained_variance_ratio_.sum()),
        genre_precision_at_10=float(np.mean(nearby)),
        random_genre_precision_at_10=float(np.mean(random_scores)),
        example=recommend(bundle, catalog.track_id.iat[0], 5),
    )
    (out / "results.json").write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))


def serve(bundle, port):
    """Serve a read-only JSON API with a model bundle loaded once at startup."""
    catalog = bundle["catalog"]
    searchable = (catalog.track_name + " " + catalog.artists).str.casefold()

    web_dir = Path(__file__).resolve().with_name("web")
    asset_types = {
        "/": ("index.html", "text/html; charset=utf-8"),
        "/console.css": ("console.css", "text/css; charset=utf-8"),
        "/console.js": ("console.js", "text/javascript; charset=utf-8"),
    }
    assets = {
        route: (path.read_bytes(), content_type)
        for route, (filename, content_type) in asset_types.items()
        if (path := web_dir / filename).is_file()
    }

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            url = urlsplit(self.path)
            if url.path in assets:
                body, content_type = assets[url.path]
                self.send_response(200)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            query = parse_qs(url.query)
            status = 200
            try:
                if url.path == "/health":
                    result = {"status": "ok", "tracks": len(catalog)}
                elif url.path == "/search":
                    term = query.get("q", [""])[0].strip().casefold()
                    if not 1 <= len(term) <= 120:
                        raise ValueError("q must be between 1 and 120 characters.")
                    fields = ["track_id", "track_name", "artists", "track_genre"]
                    result = json.loads(catalog.loc[searchable.str.contains(
                        term, regex=False), fields].head(20).to_json(orient="records"))
                elif url.path == "/recommend":
                    clean = query.get("clean_only", ["false"])[0].lower()
                    if clean not in {"true", "false"}:
                        raise ValueError("clean_only must be true or false.")
                    result = recommend(bundle, query.get("track_id", [""])[0],
                                       int(query.get("k", ["10"])[0]), clean == "true")
                else:
                    status, result = 404, {"error": "Use /health, /search, or /recommend."}
            except ValueError as error:
                status, result = 400, {"error": str(error)}
            body = json.dumps(result).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    with ThreadingHTTPServer(("127.0.0.1", port), Handler) as server:
        print(f"Song recommender listening at http://127.0.0.1:{port}", flush=True)
        server.serve_forever()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("train")
    train.add_argument("dataset", type=Path)
    train.add_argument("--playlists", type=Path, default=None, help="Path to Spotify MPD playlist JSON")
    train.add_argument("--out", type=Path, default=Path("run"))
    demo = commands.add_parser("recommend")
    demo.add_argument("track_id")
    demo.add_argument("--k", type=int, default=10)
    demo.add_argument("--clean-only", action="store_true")
    api = commands.add_parser("serve")
    api.add_argument("--port", type=int, default=8000)
    for command in [demo, api]:
        command.add_argument("--bundle", type=Path, default=Path("run/song_models.joblib"))
    args = parser.parse_args()
    if args.command == "train":
        train_project(args.dataset, args.out, playlists_path=args.playlists)
    else:
        bundle = joblib.load(args.bundle)
        if args.command == "serve":
            serve(bundle, args.port)
        else:
            print(json.dumps(recommend(bundle, args.track_id, args.k, args.clean_only), indent=2))


if __name__ == "__main__":
    main()
