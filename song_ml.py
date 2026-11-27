"""Train, evaluate, and serve a content-based song recommender."""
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
from sklearn.ensemble import (
    AdaBoostClassifier,
    RandomForestClassifier,
    RandomForestRegressor,
    VotingClassifier,
    VotingRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import (
    ConfusionMatrixDisplay, RocCurveDisplay, accuracy_score, f1_score,
    mean_absolute_error, mean_squared_error, precision_score, r2_score,
    recall_score, roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, KFold, StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.tree import DecisionTreeClassifier

SEED = 42
THRESHOLD = 60
AUDIO = [
    "danceability", "energy", "loudness", "speechiness", "acousticness",
    "instrumentalness", "liveness", "valence", "tempo", "mode",
]
IDENTITY = ["track_id", "track_name", "artists", "track_genre"]


def load_catalog(path):
    """Read the CSV or its original ZIP and retain one row per track ID."""
    raw = pd.read_csv(path)
    data = raw.dropna(subset=IDENTITY + ["popularity"]).copy()
    # Preserve every available genre tag for each ID before deduplication.
    genres = data.groupby("track_id")["track_genre"].agg(lambda g: "|".join(sorted(set(g))))
    data = data.drop_duplicates("track_id").reset_index(drop=True)
    data["track_genre"] = data["track_id"].map(genres)
    audit = {
        "raw_rows": len(raw), "tracks": len(data),
        "missing_required_rows": len(raw) - int(raw[IDENTITY + ["popularity"]].notna().all(axis=1).sum()),
        "repeated_id_rows": int(raw[raw[IDENTITY + ["popularity"]].notna().all(axis=1)].duplicated("track_id").sum()),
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
    """Export descriptive statistics and four complementary EDA charts."""
    numeric = x.assign(popularity=data.popularity)
    summary = numeric.describe().T
    summary["median"] = numeric.median()
    summary["variance"] = numeric.var()
    summary["skew"] = numeric.skew()
    summary.to_csv(out / "descriptive_statistics.csv")
    numeric.corr().to_csv(out / "correlations.csv")
    fig, ax = plt.subplots(2, 2, figsize=(11, 8), layout="constrained")
    ax[0, 0].hist(data.popularity, bins=25, color="#235789")
    ax[0, 0].axvline(THRESHOLD, color="#a43136", linestyle="--")
    ax[0, 0].set(title="Popularity distribution", xlabel="Popularity", ylabel="Tracks")
    groups = [x.loc[data.popularity < THRESHOLD, "danceability"].dropna(),
              x.loc[data.popularity >= THRESHOLD, "danceability"].dropna()]
    ax[0, 1].boxplot(groups, showfliers=False)
    ax[0, 1].set_xticks([1, 2], ["Below 60", "60 or above"])
    ax[0, 1].set(title="Danceability by popularity class", ylabel="Danceability")
    sample = x.sample(min(len(x), 3500), random_state=SEED)
    ax[1, 0].scatter(sample.energy, sample.loudness, alpha=.22, s=8)
    ax[1, 0].set(title="Energy and loudness", xlabel="Energy", ylabel="Loudness (dB)")
    cols = ["energy", "loudness", "acousticness", "valence", "danceability", "popularity"]
    im = ax[1, 1].imshow(numeric[cols].corr(), cmap="RdBu_r", vmin=-1, vmax=1)
    ax[1, 1].set_xticks(range(len(cols)), cols, rotation=35, ha="right")
    ax[1, 1].set_yticks(range(len(cols)), cols)
    ax[1, 1].set_title("Pearson correlations")
    fig.colorbar(im, ax=ax[1, 1], shrink=.75)
    fig.savefig(out / "exploration.png", dpi=150)
    plt.close(fig)


def pipeline(model, *steps):
    # Each cross-validation fold learns its own imputation and scaling parameters.
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), *steps, model)


def fit_models(x, y, train, test, out):
    """Tune on training folds and evaluate every syllabus model family and ensemble on untouched tracks."""
    target = (y >= THRESHOLD).astype(int)
    
    # Syllabus Unit 4, Unit 5 Models & Ensembles (Bagging, Boosting, Voting)
    base_lr = LogisticRegression(C=0.1, class_weight="balanced", max_iter=500)
    base_dt = DecisionTreeClassifier(max_depth=6, class_weight="balanced", random_state=SEED)
    base_rf = RandomForestClassifier(n_estimators=50, max_depth=8, class_weight="balanced", random_state=SEED, n_jobs=-1)

    classifiers = {
        "Logistic regression": (
            pipeline(LogisticRegression(max_iter=500)),
            {"logisticregression__C": [.1, 1, 10],
             "logisticregression__class_weight": [None, "balanced"]},
        ),
        "Decision tree": (
            pipeline(DecisionTreeClassifier(random_state=SEED, min_samples_leaf=25)),
            {"decisiontreeclassifier__max_depth": [4, 8, 12],
             "decisiontreeclassifier__criterion": ["gini", "entropy"],
             "decisiontreeclassifier__class_weight": [None, "balanced"]},
        ),
        "Random Forest (Bagging)": (
            pipeline(RandomForestClassifier(random_state=SEED, n_jobs=-1, class_weight="balanced")),
            {"randomforestclassifier__n_estimators": [50, 100],
             "randomforestclassifier__max_depth": [6, 10]},
        ),
        "AdaBoost (Boosting)": (
            pipeline(AdaBoostClassifier(random_state=SEED)),
            {"adaboostclassifier__n_estimators": [50, 100],
             "adaboostclassifier__learning_rate": [0.5, 1.0]},
        ),
        "Ensemble Voting Classifier": (
            pipeline(VotingClassifier(
                estimators=[("lr", base_lr), ("dt", base_dt), ("rf", base_rf)],
                voting="soft"
            )),
            {},
        ),
    }

    # Syllabus Unit 3 & Unit 5 Regressors & Ensembles
    base_reg_rf = RandomForestRegressor(n_estimators=50, max_depth=10, random_state=SEED, n_jobs=-1)
    regressors = {
        "Multiple linear regression": (pipeline(LinearRegression()), {}),
        "Polynomial regression": (
            pipeline(LinearRegression(), PolynomialFeatures(include_bias=False)),
            {"polynomialfeatures__degree": [1, 2]},
        ),
        "Ridge regression": (
            pipeline(Ridge()),
            {"ridge__alpha": [0.1, 1.0, 10.0]},
        ),
        "Random Forest Regressor (Bagging)": (
            pipeline(RandomForestRegressor(random_state=SEED, n_jobs=-1)),
            {"randomforestregressor__n_estimators": [50],
             "randomforestregressor__max_depth": [8, 12]},
        ),
        "Ensemble Voting Regressor": (
            pipeline(VotingRegressor(
                estimators=[("lr", LinearRegression()), ("ridge", Ridge(alpha=1.0)), ("rf", base_reg_rf)]
            )),
            {},
        ),
    }
    results, winners = {}, {}
    fig, ax = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for task, models, labels, cv, score in [
        ("classification", classifiers, target, StratifiedKFold(3, shuffle=True, random_state=SEED), "f1"),
        ("regression", regressors, y, KFold(3, shuffle=True, random_state=SEED), "neg_root_mean_squared_error"),
    ]:
        best_cv = -np.inf
        results[task] = {}
        for name, (model, grid) in models.items():
            search = GridSearchCV(model, grid, cv=cv, scoring=score)
            search.fit(x.iloc[train], labels.iloc[train])
            pred = search.predict(x.iloc[test])
            actual = labels.iloc[test]
            stats = {
                "parameters": search.best_params_,
                "cv_score": float(search.best_score_ if task == "classification" else -search.best_score_),
                "cv_sd": float(search.cv_results_["std_test_score"][search.best_index_]),
            }
            if task == "classification":
                prob = search.predict_proba(x.iloc[test])[:, 1]
                stats.update(accuracy=accuracy_score(actual, pred),
                             precision=precision_score(actual, pred, zero_division=0),
                             recall=recall_score(actual, pred, zero_division=0),
                             f1=f1_score(actual, pred, zero_division=0),
                             auc=roc_auc_score(actual, prob))
                RocCurveDisplay.from_predictions(actual, prob, name=name, ax=ax[1])
            else:
                mse = mean_squared_error(actual, pred)
                stats.update(mse=mse, rmse=np.sqrt(mse), mae=mean_absolute_error(actual, pred),
                             r2=r2_score(actual, pred))
            results[task][name] = stats
            pd.DataFrame(search.cv_results_).to_csv(out / (name.replace(" ", "_") + "_cv.csv"), index=False)
            if search.best_score_ > best_cv:
                best_cv = search.best_score_
                winners[task] = name, search.best_estimator_
    name, model = winners["classification"]
    matrix = ConfusionMatrixDisplay.from_predictions(target.iloc[test], model.predict(x.iloc[test]), ax=ax[0])
    matrix.ax_.set_title(name + " confusion matrix")
    fig.savefig(out / "classification.png", dpi=150)
    plt.close(fig)
    for task in winners:
        results[task + "_winner"] = winners[task][0]
    results["majority_accuracy"] = float((target.iloc[test] == target.iloc[train].mode().iat[0]).mean())
    results["mean_baseline_rmse"] = float(np.sqrt(mean_squared_error(
        y.iloc[test], np.full(len(test), y.iloc[train].mean()))))
    return results, winners


def nearest(catalog, embedding, seed, k, clean_only):
    """Rank by Euclidean proximity in the PCA feature space."""
    distance = np.linalg.norm(embedding - embedding[seed], axis=1)
    valid = np.arange(len(catalog)) != seed
    if clean_only:
        valid &= catalog.explicit.eq(False).to_numpy()
    eligible = np.flatnonzero(valid)
    # Use track ID as a deterministic secondary key for distance ties.
    order = np.lexsort((catalog.track_id.to_numpy()[eligible], distance[eligible]))
    picks = eligible[order[:k]]
    return picks, distance[picks]


def recommend(bundle, track_id, k=10, clean_only=False):
    """Return catalog neighbors and their two independent popularity estimates."""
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
    """Create the model bundle and reproducible analysis outputs with optional user preferences."""
    out.mkdir(parents=True, exist_ok=True)
    data, audit = load_catalog(dataset)
    x, y = features(data), data.popularity
    explore(data, x, out)
    train, test = train_test_split(np.arange(len(data)), test_size=.2,
                                   stratify=y >= THRESHOLD, random_state=SEED)
    results, winners = fit_models(x, y, train, test, out)
    space = pipeline(PCA(n_components=.90, svd_solver="full"))
    space.fit(x.iloc[train])
    audio_embedding = space.transform(x)

    lookup = {tid: i for i, tid in enumerate(data.track_id)}
    
    # Collaborative filtering item embeddings from user playlist preferences
    cf_dim = 32
    cf_embedding = np.zeros((len(data), cf_dim), dtype=np.float32)
    has_cf = False
    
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

    # Assess catalog proximity on unseen seeds and unseen candidates only.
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
    catalog["probability_popularity_ge_60"] = winners["classification"][1].predict_proba(x)[:, 1].round(4)
    catalog["predicted_popularity"] = winners["regression"][1].predict(x).clip(0, 100).round(2)
    bundle = {
        "catalog": catalog, "embedding": embedding,
        "lookup": lookup,
        "projection": space, "models": winners,
        "has_cf": has_cf,
    }
    joblib.dump(bundle, out / "song_models.joblib", compress=3)
    results.update(audit=audit, train=len(train), test=len(test),
                   positive_rate=float((y >= THRESHOLD).mean()),
                   pca_components=int(space[-1].n_components_),
                   pca_variance=float(space[-1].explained_variance_ratio_.sum()),
                   genre_precision_at_10=float(np.mean(nearby)),
                   random_genre_precision_at_10=float(np.mean(random_scores)),
                   example=recommend(bundle, catalog.track_id.iat[0], 5))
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
