"""Generate an offline dashboard and chart images for the Aftertone pipeline."""
import argparse
import base64
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from html import escape
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from textwrap import shorten
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import StrMethodFormatter
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split

from evaluate_mpd import evaluate_playlists
from recommender import (
    AUDIO,
    AUDIO_VARIANCE,
    COLLABORATIVE_DIM,
    IDENTITY,
    SEED,
    features,
    fit_audio,
    fit_collaborative,
    fuse_embeddings,
    genre_precision,
    load_catalog,
    playlist_matrix,
    recommend,
)

GREEN = "#28664e"
PURPLE = "#64519b"
AMBER = "#ad5d36"
GRAY = "#777e78"
PALETTE = {"Audio only": GREEN, "Hybrid": PURPLE, "Random": GRAY}
FEATURE_LABELS = {
    "acousticness": "Acoustic",
    "danceability": "Danceability",
    "key_fifths_cos": "Key fifths cos",
    "key_fifths_sin": "Key fifths sin",
    "log_duration_min": "Log duration",
    "speechiness": "Speechiness",
    "sqrt_instrumentalness": "Sqrt instrumental",
    "tempo_octave_cos": "Tempo octave cos",
    "tempo_octave_sin": "Tempo octave sin",
}


@dataclass
class Chart:
    filename: str
    title: str
    inference: str
    method: str = ""
    wide: bool = False


@dataclass
class Stage:
    key: str
    title: str
    charts: list[Chart] = field(default_factory=list)
    note: str = ""
    output: dict = field(default_factory=dict)
    elapsed_ms: float | None = None


def figure(width=6.5, height=3.0):
    return plt.subplots(figsize=(width, height), layout="constrained")


def save(out, fig, key, title, inference, method="", *, wide=False):
    filename = key + ".png"
    try:
        fig.savefig(out / filename, dpi=150, facecolor="white")
    finally:
        plt.close(fig)
    return Chart(filename, title, inference, method, wide)


def label_feature(name):
    return FEATURE_LABELS.get(name, name.title())


def labeled_bars(ax, labels, values, colors, formatter):
    bars = ax.barh(labels, values, color=colors, height=.58)
    ax.invert_yaxis()
    ax.bar_label(bars, labels=[formatter(value) for value in values], padding=5)
    ax.set_xlim(0, max(values) * 1.24 if max(values) > 0 else 1)
    ax.grid(axis="x", alpha=.65)
    ax.set_axisbelow(True)


def catalog_charts(data, audit, out):
    fig, ax = figure()
    missing = audit["missing_required_rows"]
    complete = audit["raw_rows"] - missing
    labeled_bars(ax, ["Source rows", "Required metadata present", "Unique tracks"],
                 [audit["raw_rows"], complete, len(data)], [GRAY, "#63937c", GREEN],
                 lambda value: f"{value:,}")
    ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    ax.set_xlabel("Rows or tracks")
    cleaning = save(
        out, fig, "catalog-cleaning", "Catalog cleaning",
        f"{missing:,} {'row' if missing == 1 else 'rows'} lacked required metadata and "
        f"{audit['repeated_id_rows']:,} more repeated a track ID. The model works with "
        f"{len(data):,} unique tracks after keeping all available genre tags per ID.",
    )

    genres = data.track_genre.str.split("|").explode().value_counts()
    top = genres.head(8)
    multiple = int(data.track_genre.str.contains("|", regex=False).sum())
    maximum = top.iloc[0]
    leaders = int(genres.eq(maximum).sum())
    lead = (f"{leaders} genre tags tie for the highest count at {maximum:,} tracks each."
            if leaders > 1 else f"“{top.index[0]}” has the most tracks ({maximum:,}).")
    fig, ax = figure(height=3.4)
    labeled_bars(ax, top.index, top.values, GREEN, lambda value: f"{value:,}")
    ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    ax.set_xlabel("Tracks with the tag")
    distribution = save(
        out, fig, "genre-coverage", "Most represented genre tags",
        f"{lead} {multiple:,} tracks ({multiple / len(data):.1%}) carry more than one tag, "
        "so genre counts overlap.",
        f"Top {len(top)} of {len(genres)} tags after cleaning.",
    )
    return [cleaning, distribution]


def engineered_feature_chart(data, x, out):
    fig, axes = plt.subplots(2, 2, figsize=(8.5, 6.1), layout="constrained")
    duration = data.duration_ms / 60000
    order = np.argsort(duration.to_numpy())
    axes[0, 0].plot(duration.iloc[order], x.log_duration_min.iloc[order], color=GREEN)
    axes[0, 0].set(title="Log duration", xlabel="Duration (minutes)", ylabel="Log-duration feature")

    order = np.argsort(data.instrumentalness.to_numpy())
    axes[0, 1].plot(data.instrumentalness.iloc[order], x.sqrt_instrumentalness.iloc[order], color=GREEN,
                    label="Square root")
    axes[0, 1].plot([0, 1], [0, 1], color=GRAY, linestyle="--", label="Original scale")
    axes[0, 1].set(title="Square-root instrumentalness", xlabel="Catalog score", ylabel="Model input")
    axes[0, 1].legend()

    valid = data.tempo.between(60, 240)
    tempos = data.tempo[valid].sort_values()
    axes[1, 0].plot(tempos, x.loc[tempos.index, "tempo_octave_sin"], color=GREEN, label="Sine")
    axes[1, 0].plot(tempos, x.loc[tempos.index, "tempo_octave_cos"], color=PURPLE, label="Cosine")
    for bpm in (80, 160):
        axes[1, 0].axvline(bpm, color=GRAY, linestyle=":", linewidth=1)
    axes[1, 0].set(title="Half-time and double-time tempo", xlabel="Tempo (BPM)", ylabel="Model input",
                   xticks=[60, 80, 120, 160, 240], xlim=(60, 240), ylim=(-1.1, 1.1))
    axes[1, 0].legend()

    key_ax = axes[1, 1]
    key_ax.set(title="Harmonic key on the circle of fifths", aspect="equal")
    key_ax.set_axis_off()
    if "key_fifths_cos" in x and x.key_fifths_cos.notna().any():
        names = ["C", "C♯", "D", "E♭", "E", "F", "F♯", "G", "A♭", "A", "B♭", "B"]
        key_points = x[["key_fifths_cos", "key_fifths_sin"]].assign(key=pd.to_numeric(data.key, errors="coerce"))
        key_points = key_points.dropna().drop_duplicates("key")
        key_ax.add_patch(plt.Circle((0, 0), 1, fill=False, edgecolor="#c7d0c7"))
        key_ax.scatter(key_points.key_fifths_cos, key_points.key_fifths_sin, color=PURPLE, s=15)
        for item in key_points.itertuples():
            key_ax.text(1.16 * item.key_fifths_cos, 1.16 * item.key_fifths_sin, names[int(item.key)],
                        ha="center", va="center")
        key_ax.set(xlim=(-1.3, 1.3), ylim=(-1.25, 1.25))
    else:
        key_ax.text(.5, .5, "No usable key values", ha="center", va="center", transform=key_ax.transAxes)

    return save(
        out, fig, "engineered-features", "How the four audio features are transformed",
        "Log duration compresses long tracks and the square root spreads out small nonzero instrumentalness scores. "
        "The tempo curves repeat when BPM doubles, and adjacent key positions are a perfect fifth apart.",
        "Curves and key points use catalog inputs and their encoded values. The tempo panel shows 60–240 BPM.",
        wide=True,
    )


def feature_charts(data, x, out):
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 3.0), layout="constrained", sharey=True)
    summaries = {}
    for ax, feature, color in zip(axes, ("danceability", "energy"), (GREEN, AMBER)):
        values = x[feature].dropna()
        bins = np.linspace(0, 1, 26)
        ax.hist(values, bins=bins, color=color, alpha=.86)
        if not values.empty:
            quartiles = values.quantile([.25, .5, .75])
            median = quartiles.loc[.5]
            ax.axvline(median, color="#252c26", linestyle="--", linewidth=1.4)
            summaries[feature] = (median, quartiles.loc[.75] - quartiles.loc[.25])
        ax.set(xlim=(0, 1), xlabel=feature.title())
    axes[0].set_ylabel("Tracks")
    axes[0].yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    observed = [f"{name} {median:.2f}" for name, (median, _) in summaries.items()]
    inference = ("Observed medians are " + " and ".join(observed) + "."
                 if observed else "The catalog contains no observed values for these two features.")
    if len(summaries) == 2:
        dance_spread = summaries["danceability"][1]
        energy_spread = summaries["energy"][1]
        inference += (f" The middle half spans {dance_spread:.2f} for danceability and "
                      f"{energy_spread:.2f} for energy on the same 0–1 scale.")
    distributions = save(
        out, fig, "audio-distributions", "Danceability and energy", inference,
        "Spotify feature values use a 0–1 scale. Dashed lines show medians for available values.",
    )

    correlation = x.corr()
    labels = [label_feature(name) for name in correlation.columns]
    fig, ax = figure(height=4.2)
    heatmap = ax.imshow(correlation.to_numpy(), vmin=-1, vmax=1, cmap="RdBu_r")
    ax.set_xticks(range(len(labels)), labels, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(len(labels)), labels, fontsize=8)
    fig.colorbar(heatmap, ax=ax, shrink=.79, label="Pearson r")
    raw_columns = [name for name in AUDIO if name in correlation]
    base = correlation.loc[raw_columns, raw_columns]
    pairs = base.where(np.triu(np.ones(base.shape, dtype=bool), k=1)).stack()
    if pairs.empty:
        inference = "The available raw audio features have too little joint variation to estimate pairwise correlation."
    else:
        first, second = pairs.abs().idxmax()
        inference = (f"{label_feature(first)} and {label_feature(second).lower()} have the strongest "
                     f"pairwise correlation among the original audio features (r = {pairs.loc[first, second]:+.2f}).")
    heatmap = save(
        out, fig, "feature-correlations", "Correlations between model features", inference,
        "Positive and negative values show the direction of a linear relationship. Blank cells lack a defined correlation.",
    )
    return [distributions, heatmap, engineered_feature_chart(data, x, out)]


def acoustic_charts(x, space, train, out):
    training = x.iloc[train]
    imputed = space[0].transform(training)
    standardized = space[1].transform(imputed)
    names = space[0].get_feature_names_out()
    raw_std = np.sqrt(space[1].var_)
    scaled_std = standardized.std(axis=0)
    varying = raw_std > 0
    ordered = np.flatnonzero(varying)[np.argsort(raw_std[varying])[::-1]]

    fig, ax = figure(height=3.7)
    ranks = np.arange(len(ordered))
    ax.hlines(ranks, np.minimum(raw_std[ordered], scaled_std[ordered]),
              np.maximum(raw_std[ordered], scaled_std[ordered]), colors="#c7d0c7", linewidth=1.6)
    ax.scatter(raw_std[ordered], ranks, color=AMBER, label="After imputation", zorder=3)
    ax.scatter(scaled_std[ordered], ranks, color=GREEN, marker="D", s=24, label="After scaling", zorder=3)
    ax.set_yticks(ranks, [label_feature(name) for name in names[ordered]], fontsize=8)
    ax.set(xscale="log", xlabel="Training standard deviation (log scale)")
    ax.invert_yaxis()
    ax.legend(loc="lower right")
    missing = int(training.isna().sum().sum())
    largest = ordered[0]
    scaling = save(
        out, fig, "feature-scaling", "What standardization changes",
        f"Before scaling, {label_feature(names[largest]).lower()} had the largest numeric spread "
        f"({raw_std[largest]:.2f} in its own units). Scaling puts the {len(ordered)} varying features near "
        f"unit standard deviation, giving PCA comparable input scales. Training contained {missing:,} "
        "missing feature cells before imputation.",
        "Medians and scaling statistics are fitted on the training rows. Constant and entirely missing columns are excluded from the log plot.",
    )

    variance = PCA(svd_solver="full").fit(standardized).explained_variance_ratio_
    cumulative = np.cumsum(variance) * 100
    components = np.arange(1, len(variance) + 1)
    kept = space[-1].n_components_
    retained = space[-1].explained_variance_ratio_.sum()
    target = AUDIO_VARIANCE * 100
    fig, ax = figure(height=3.7)
    ax.bar(components, variance * 100, color="#c9dbce", label="Per component")
    ax.plot(components, cumulative, color=GREEN, marker="o", markersize=4, label="Cumulative")
    ax.axhline(target, linestyle="--", color=GRAY, linewidth=1, label=f"{target:.0f}% target")
    ax.axvline(kept, linestyle=":", color=PURPLE, linewidth=1.4)
    ax.scatter(kept, retained * 100, color=PURPLE, zorder=4)
    ax.set(ylim=(0, 105), xticks=components, xlabel="Principal component", ylabel="Explained variance (%)")
    ax.legend(loc="center right")
    projection = save(
        out, fig, "pca-variance", "How many PCA components are kept?",
        f"The model keeps {kept} components from {standardized.shape[1]} standardized features "
        f"and retains {retained:.2%} of training variance. This measures compression of the audio features.",
        f"The cutoff is fitted on {len(train):,} tracks. Recommendation evaluation appears below.",
    )
    return [scaling, projection]


def playlist_charts(matrix, track_columns, lookup, singular_values, out):
    catalog_columns = [column for track_id, column in track_columns.items() if track_id in lookup]
    overlap = matrix[:, catalog_columns].getnnz(axis=1)
    bins = [int(mask.sum()) for mask in
            (overlap == 0, overlap == 1, (overlap >= 2) & (overlap <= 5),
             (overlap >= 6) & (overlap <= 10), overlap > 10)]
    fig, ax = figure()
    ax.bar(["0", "1", "2–5", "6–10", "11+"], bins, color=[GRAY, GRAY, GREEN, GREEN, GREEN])
    ax.bar_label(ax.containers[0], padding=3)
    ax.set(ylim=(0, max(bins) * 1.25 or 1), xlabel="Distinct catalog tracks per playlist", ylabel="Playlists")
    eligible = sum(bins[2:])
    chart = save(
        out, fig, "playlist-overlap", "How much of each playlist is in the catalog?",
        f"{eligible:,} of {len(overlap):,} playlists have at least two catalog tracks. "
        "A playlist needs two matches to supply a seed and a target for continuation.",
        f"{len(catalog_columns):,} unique playlist tracks match the catalog out of {len(track_columns):,} in the slice.",
    )
    if not singular_values.size:
        return [chart]

    ranked = np.sort(singular_values)[::-1]
    density = matrix.nnz / (matrix.shape[0] * matrix.shape[1])
    retained = np.dot(ranked, ranked) / np.dot(matrix.data, matrix.data)
    fig, ax = figure()
    ax.plot(np.arange(1, len(ranked) + 1), ranked, color=PURPLE, marker="o", markersize=3)
    ax.set(xlabel="SVD factor (ordered by strength)", ylabel="Singular value")
    spectrum = save(
        out, fig, "svd-spectrum", "Strength of the playlist factors",
        f"Only {density:.3%} of the playlist–track matrix has recorded interactions. "
        f"The retained {len(ranked)} factors capture {retained:.1%} of the matrix’s squared magnitude, "
        "concentrating the strongest co-occurrence patterns.",
        f"Full slice matrix shape is {matrix.shape[0]:,} playlists by {matrix.shape[1]:,} unique tracks.",
    )
    return [chart, spectrum]


def fusion_chart(data, embedding, acoustic_dims, out):
    audio_power = (embedding[:, :acoustic_dims] ** 2).sum(axis=1)
    playlist_power = (embedding[:, acoustic_dims:] ** 2).sum(axis=1)
    has_playlist = playlist_power > 0
    groups = [
        (label, mask) for label, mask in
        [("With playlist factors", has_playlist), ("Without playlist factors", ~has_playlist)]
        if mask.any()
    ]
    labels = [label for label, _ in groups]
    acoustic = np.array([audio_power[mask].mean() for _, mask in groups]) * 100
    collaborative = np.array([playlist_power[mask].mean() for _, mask in groups]) * 100
    fig, ax = figure()
    ax.barh(labels, acoustic, color=GREEN, height=.44, label="Audio")
    ax.barh(labels, collaborative, left=acoustic, color=PURPLE, height=.44, label="Playlist")
    ax.invert_yaxis()
    ax.set(xlim=(0, 100), xlabel="Average share of squared embedding length (%)")
    if has_playlist.any():
        ax.legend(loc="lower center", bbox_to_anchor=(.5, 1), ncol=2)
        first_audio, first_playlist = acoustic[0], collaborative[0]
        inference = (
            f"{int(has_playlist.sum()):,} of {len(data):,} tracks ({has_playlist.mean():.1%}) "
            f"have a nonzero playlist block. Their average split is {first_audio:.0f}% audio and "
            f"{first_playlist:.0f}% playlist. Tracks without playlist factors are represented by audio alone."
        )
    else:
        inference = "This run represents all catalog tracks with audio alone because it has no usable playlist factors."
    return save(
        out, fig, "embedding-fusion", "Which signal represents each track?", inference,
        "Shares describe vector length. A ranking depends on the distance between two tracks.",
    )


def genre_chart(data, test, embeddings, out):
    k = min(10, len(test) - 1)
    scores = {}
    for label, embedding in embeddings.items():
        scores[label], baseline = genre_precision(data, test, embedding, k)
    scores["Random"] = baseline

    fig, ax = figure()
    names = list(scores)
    labeled_bars(ax, names, [value * 100 for value in scores.values()],
                 [PALETTE[label] for label in names], lambda value: f"{value:.2f}%")
    ax.set_xlabel(f"Genre precision@{k} (%)")
    primary = "Hybrid" if "Hybrid" in scores else "Audio only"
    inference = (
        f"{scores[primary]:.2%} of {primary.lower()} suggestions share a genre tag with the seed, "
        f"compared with {baseline:.2%} for random."
    )
    if "Hybrid" in scores:
        delta = (scores["Hybrid"] - scores["Audio only"]) * 100
        inference += f" The hybrid differs from audio only by {delta:+.2f} percentage points."
    method = (
        f"The {min(250, len(test)):,} sampled seeds and the full candidate pool come from the "
        f"{len(test):,}-track acoustic holdout. Shared genre tags are a proxy for similarity."
    )
    if "Hybrid" in scores:
        method += " Playlist factors may include tracks from the acoustic holdout."
    chart = save(out, fig, "genre-precision", "Do neighbors share a genre tag?", inference, method)
    return chart, {"k": k, "holdout_tracks": len(test), "sample_seeds": min(250, len(test)), "scores": scores}


def held_out_playlist_charts(data, lookup, audio_projection, audio_embedding, playlists, out):
    train, test = train_test_split(playlists, test_size=.2, random_state=SEED)
    matrix, columns = playlist_matrix(train)
    collaborative, _, _ = fit_collaborative(matrix, columns, lookup)
    embeddings = {"Audio only": audio_embedding}
    if collaborative is not None:
        embeddings["Hybrid"] = fuse_embeddings(audio_projection, collaborative)
    scores = evaluate_playlists(data, embeddings, lookup, test)
    scores.update(train_playlists=len(train), test_playlists=len(test))
    evaluated = scores["playlists_evaluated"]
    if not evaluated:
        return [], "The playlist test split had no playlists with two catalog tracks.", None, scores

    methods = {
        ("Random" if label == "random" else label): results
        for label, results in scores["scores"].items()
    }
    primary = "Hybrid" if "Hybrid" in methods else "Audio only"
    model_name = "the hybrid model" if primary == "Hybrid" else "the audio-only model"
    k_values = scores["k_values"]
    comparisons = [
        ("hit", "Playlist hit rate on unseen playlists", 10,
         "at least one target appeared in the top ten"),
        ("recall", "Playlist recall on unseen playlists", 50,
         "of the target tracks were recovered on average at 50 recommendations"),
    ]
    charts = []
    for metric, title, focus_k, explanation in comparisons:
        fig, ax = figure()
        for label, results in methods.items():
            values = [results[f"{metric}@{k}"] * 100 for k in k_values]
            ax.plot(k_values, values, color=PALETTE[label], marker="o", label=label,
                    linestyle="--" if label == "Random" else "-")
        ax.set(xlabel="Recommendation list size", ylabel=f"{metric.title()} rate (%)" if metric == "hit" else "Recall (%)",
               xticks=k_values, ylim=(0, None))
        ax.legend()
        values = methods[primary]
        score = values[f"{metric}@{focus_k}"]
        if metric == "hit":
            inference = f"For {score:.1%} of eligible playlists, {explanation} with {model_name}."
        else:
            inference = f"With {model_name}, {score:.1%} {explanation}."
        if primary == "Hybrid":
            comparison = methods["Audio only"][f"{metric}@{focus_k}"]
            inference += f" Audio only reached {comparison:.1%} at the same cutoff."
        method = (
            f"{evaluated:,} eligible playlists out of {len(test):,} withheld before fitting the "
            f"playlist factors on {len(train):,} other playlists. The first catalog track is the seed, "
            "and the remaining distinct catalog tracks are targets."
        )
        if metric == "hit":
            method += f" {primary} MRR@50 is {values['mrr']:.4f}."
        if collaborative is None:
            method += " The training split had insufficient signal for a hybrid fit."
        charts.append(save(out, fig, f"playlist-{metric}", title, inference, method))
    headline = (f"{methods[primary]['hit@10']:.1%}", f"{primary} on {evaluated:,} eligible held-out playlists")
    return charts, "", headline, scores


def example_chart(data, bundle, seed_id, out):
    seed = data.iloc[bundle["lookup"][seed_id]]
    recommendations = recommend(bundle, seed_id, k=min(8, len(data) - 1))
    genres = set(seed.track_genre.split("|"))
    shared = sum(bool(genres.intersection(track["track_genre"].split("|"))) for track in recommendations)
    distances = [track["audio_distance"] for track in recommendations]
    fig, ax = figure(height=3.6)
    labels = [shorten(track["track_name"], width=34, placeholder="…") for track in recommendations]
    bars = ax.barh(np.arange(len(labels)), distances, color=[GREEN] + ["#8eb19c"] * (len(labels) - 1), height=.58)
    ax.set_yticks(np.arange(len(labels)), labels, fontsize=8)
    ax.invert_yaxis()
    ax.set(xlabel="Distance in the recommendation embedding", xlim=(0, max(distances) * 1.25 or 1))
    ax.bar_label(bars, labels=[f"{value:.3f}" for value in distances], padding=5)
    top = recommendations[0]
    chart = save(
        out, fig, "recommendation-example", f"Neighbors for “{seed.track_name}”",
        f"“{top['track_name']}” ranks first at a distance of {distances[0]:.3f}. "
        f"{shared} of the {len(recommendations)} displayed tracks share a catalog genre tag with the seed.",
        f"Seed artist is {seed.artists.replace(';', ', ')}. Smaller distances mean closer tracks in the fitted representation.",
    )
    return chart, {"seed": json.loads(seed[IDENTITY + ["explicit"]].to_json()), "recommendations": recommendations}


def ranker_benchmark_charts(report, out):
    ranks = report["ranks"]
    labels = list(ranks)
    baseline = ranks["Current app"]
    direct = ranks["Track co-occurrence"]
    combined = ranks["Track, artist and popularity"]
    folds = report["folds"]
    colors_by_ranker = {"Current app": GRAY, "Track co-occurrence": GREEN, "Track, artist and popularity": AMBER}
    colors = [colors_by_ranker.get(name, "#9baba1") for name in labels]
    fold_note = f"{report['eligible_playlists']:,} eligible queries across {len(folds)} held-out playlist folds."

    fig, axes = plt.subplots(1, 3, figsize=(10.6, 4.5), sharey=True, layout="constrained")
    for ax, (score, title) in zip(axes, [
        ("hit@10", "Hit@10"), ("recall@50", "Recall@50"), ("shared_artist@10", "Same artist in top 10"),
    ]):
        values = [ranks[name][score] * 100 for name in labels]
        bars = ax.barh(labels, values, color=colors, height=.62)
        ax.bar_label(bars, labels=[f"{value:.1f}%" for value in values], padding=3, fontsize=7.5)
        ax.set(title=title, xlim=(0, max(values) * 1.28 or 1), xlabel="Percent")
        ax.grid(axis="x", alpha=.65)
        ax.set_axisbelow(True)
    axes[0].invert_yaxis()
    overview = save(
        out, fig, "ranker-benchmark", "Ranking quality and artist variety",
        f"Direct co-occurrence moves Hit@10 from {baseline['hit@10']:.2%} to {direct['hit@10']:.2%}. "
        f"Adding artist and popularity signals reaches {combined['recall@50']:.2%} Recall@50 "
        f"with {combined['shared_artist@10']:.2%} same-artist results in the top ten.",
        fold_note + " Each panel uses its own percentage scale.", wide=True,
    )

    fig, ax = figure(height=3.6)
    fold_numbers = [entry["fold"] for entry in folds]
    for name, color in colors_by_ranker.items():
        values = [entry["hit_at_10"].get(name, np.nan) * 100 for entry in folds]
        ax.plot(fold_numbers, values, marker="o", color=color, label=name)
    ax.set(xlabel="Held-out playlist fold", ylabel="Hit@10 (%)", xticks=fold_numbers, ylim=(0, None))
    ax.legend(loc="lower right")
    wins = sum(entry["hit_at_10"].get("Track co-occurrence", -1) >
               entry["hit_at_10"].get("Current app", -1) for entry in folds)
    consistency = save(
        out, fig, "ranker-folds", "Top-10 retrieval across folds",
        f"Direct track co-occurrence improved Hit@10 in {wins} of {len(folds)} folds. "
        "The fold-to-fold range shows how the result varies with the playlists held out.",
        fold_note + " Each fold refits playlist signals on its training playlists.",
        wide=True,
    )
    return [overview, consistency]


def write_dashboard(out, stages, metrics, source):
    stylesheet = Path(__file__).with_name("dashboard") / "style.css"
    css = stylesheet.read_text(encoding="utf-8")
    navigation = "\n".join(
        f'<a href="#{stage.key}">{escape(stage.title)}</a>' for stage in stages
    )
    cards = "\n".join(
        f'<div><dt>{escape(label)}</dt><dd class="metric-value">{escape(value)}</dd>'
        f'<dd class="metric-detail">{escape(detail)}</dd></div>'
        for label, value, detail in metrics
    )
    sections = []
    for stage in stages:
        figures = []
        for chart in stage.charts:
            image = base64.b64encode((out / chart.filename).read_bytes()).decode("ascii")
            method = f'<p class="method">{escape(chart.method)}</p>' if chart.method else ""
            chart_class = "chart chart-wide" if chart.wide else "chart"
            figures.append(f"""<figure class="{chart_class}">
  <h3>{escape(chart.title)}</h3>
  <img src="data:image/png;base64,{image}" alt="{escape(chart.title)}" loading="lazy">
  <figcaption>
    <p class="inference"><strong>Inference</strong><span>{escape(chart.inference)}</span></p>
    {method}
  </figcaption>
</figure>""")
        note = f'<p class="stage-note">{escape(stage.note)}</p>' if stage.note else ""
        grid = f'<div class="chart-grid">{"".join(figures)}</div>' if figures else ""
        sections.append(f"""<section class="stage" id="{stage.key}" aria-labelledby="{stage.key}-title">
  <div class="section-heading"><h2 id="{stage.key}-title">{escape(stage.title)}</h2></div>
  {grid}
  {note}
</section>""")

    page = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <meta name="description" content="Charts and inferences for the Aftertone recommendation pipeline.">
  <title>Aftertone · Recommendation pipeline</title>
  <style>{css}</style>
</head>
<body id="top">
  <a class="skip" href="#main">Skip to dashboard</a>
  <header class="topbar">
    <div class="shell"><a class="brand" href="#top"><span aria-hidden="true"></span>Aftertone</a>
      <span class="topbar-label">Model dashboard</span></div>
  </header>
  <main class="shell" id="main">
    <header class="intro">
      <h1>Recommendation pipeline</h1>
      <p>Follow the data from catalog cleanup to the final ranking. Each chart includes an inference from this run.</p>
      <p class="source">{escape(source)}</p>
    </header>
    <dl class="metrics">{cards}</dl>
    <nav class="stages-nav" aria-label="Dashboard sections">{navigation}</nav>
    {"".join(sections)}
  </main>
  <footer class="shell footer"><span>Aftertone model dashboard</span><a href="#top">Back to top ↑</a></footer>
</body>
</html>
"""
    dashboard = out / "dashboard.html"
    dashboard.write_text(page, encoding="utf-8")
    return dashboard


def build_dashboard(dataset, playlists_path, out, seed_track, ranker_results=None):
    started = perf_counter()
    data, audit = load_catalog(dataset)
    if len(data) < 6:
        raise ValueError("The dashboard needs at least six unique catalog tracks for the acoustic holdout.")
    lookup = {track_id: index for index, track_id in enumerate(data.track_id)}
    seed_track = seed_track or data.track_id.iat[0]
    if seed_track not in lookup:
        raise ValueError(f"Track ID {seed_track!r} was not found in the catalog.")
    seed_index = lookup[seed_track]
    catalog_stage = Stage("catalog", "Catalog", catalog_charts(data, audit, out), output=audit)
    catalog_stage.elapsed_ms = (perf_counter() - started) * 1000

    started = perf_counter()
    x = features(data)
    sources = {"catalog": dataset.name, "playlists": playlists_path.name if playlists_path else None}
    ranker_report = None
    if ranker_results is not None:
        ranker_report = json.loads(ranker_results.read_text(encoding="utf-8"))
        if (ranker_report.get("sources") != sources or ranker_report.get("audio_feature_columns") != list(x.columns)
                or ranker_report.get("catalog_tracks") != len(data)):
            raise ValueError("Ranker results must match the catalog and playlist filenames, track count, and audio features.")
    feature_note = (
        "Duration in minutes is log-transformed and instrumentalness uses its square root. "
        "Tempo is encoded cyclically so doubling the BPM preserves the tempo coordinates. "
        "When key is supplied, its coordinates follow the circle of fifths."
    )
    feature_stage = Stage("audio-features", "Audio features", feature_charts(data, x, out), note=feature_note, output={
        "columns": list(x.columns),
        "missing_by_feature": x.isna().sum().to_dict(),
        "seed_track_id": seed_track,
        "seed_features": json.loads(x.iloc[seed_index].to_json()),
    })
    feature_stage.elapsed_ms = (perf_counter() - started) * 1000

    started = perf_counter()
    space, train, test = fit_audio(x)
    pca = space[-1]
    if not np.isfinite(pca.explained_variance_ratio_).all():
        raise ValueError("The audio features in the training split need variation for PCA.")
    acoustic_dims = int(pca.n_components_)
    audio_projection = space.transform(x)
    imputed_seed = space[0].transform(x.iloc[[seed_index]])
    pca_stage = Stage("preprocessing-pca", "Preprocessing and PCA", acoustic_charts(x, space, train, out), output={
        "training_tracks": len(train),
        "holdout_tracks": len(test),
        "preprocessed_columns": space[0].get_feature_names_out().tolist(),
        "seed_after_imputation": imputed_seed[0].tolist(),
        "seed_after_scaling": space[1].transform(imputed_seed)[0].tolist(),
        "seed_pca_coordinates": audio_projection[seed_index].tolist(),
        "pca_components": pca.components_.tolist(),
        "explained_variance_ratio": pca.explained_variance_ratio_.tolist(),
    })
    pca_stage.elapsed_ms = (perf_counter() - started) * 1000

    started = perf_counter()
    playlist_stage = Stage("playlist-factors", "Playlist factors")
    playlists = []
    collaborative = None
    if playlists_path is not None:
        playlists = json.loads(playlists_path.read_text(encoding="utf-8"))["playlists"]
        if playlists:
            matrix, columns = playlist_matrix(playlists)
            collaborative, singular_values, matched = fit_collaborative(matrix, columns, lookup)
            playlist_stage.charts = playlist_charts(matrix, columns, lookup, singular_values, out)
            playlist_stage.output = {
                "matrix_shape": list(matrix.shape),
                "nonzero_entries": matrix.nnz,
                "catalog_tracks_matched": matched,
                "singular_values_descending": np.sort(singular_values)[::-1].tolist(),
                "seed_playlist_vector": collaborative[seed_index].tolist() if collaborative is not None else [],
            }
            if not singular_values.size:
                playlist_stage.note = (
                    f"The playlist matrix needs more than {COLLABORATIVE_DIM} rows and columns "
                    "for this model’s SVD. This run uses audio only."
                )
            elif collaborative is None:
                playlist_stage.note = "The playlist factors have no track IDs in common with the catalog."
        else:
            playlist_stage.note = "The supplied playlist file contains no playlists."
    else:
        playlist_stage.note = "This run uses audio only. Supply a playlist JSON file to show the collaborative stage."
    if playlists_path is not None:
        playlist_stage.elapsed_ms = (perf_counter() - started) * 1000

    started = perf_counter()
    audio_embedding = fuse_embeddings(audio_projection)
    embeddings = {"Audio only": audio_embedding}
    if collaborative is not None:
        embeddings["Hybrid"] = fuse_embeddings(audio_projection, collaborative)
    main_embedding = embeddings.get("Hybrid", audio_embedding)
    covered = np.count_nonzero(np.any(main_embedding[:, acoustic_dims:] != 0, axis=1))
    fusion_stage = Stage(
        "fusion", "Hybrid embedding" if collaborative is not None else "Audio embedding",
        [fusion_chart(data, main_embedding, acoustic_dims, out)],
        output={
            "embedding_shape": list(main_embedding.shape),
            "tracks_with_playlist_vector": covered,
            "seed_audio_block": main_embedding[seed_index, :acoustic_dims].tolist(),
            "seed_playlist_block": main_embedding[seed_index, acoustic_dims:].tolist(),
        },
    )
    fusion_stage.elapsed_ms = (perf_counter() - started) * 1000
    bundle = {
        "catalog": data[IDENTITY + ["explicit"]],
        "lookup": lookup,
        "embedding": main_embedding,
    }

    started = perf_counter()
    genre, genre_output = genre_chart(data, test, embeddings, out)
    evaluation_stage = Stage("evaluation", "Evaluation", [genre], output={"genre_precision": genre_output})
    headline = None
    if len(playlists) >= 2:
        charts, evaluation_stage.note, headline, playlist_output = held_out_playlist_charts(
            data, lookup, audio_projection, audio_embedding, playlists, out,
        )
        evaluation_stage.charts.extend(charts)
        evaluation_stage.output["playlist_evaluation"] = playlist_output
    else:
        evaluation_stage.note = "Playlist continuation needs at least two playlists to create separate train and test splits."
    if ranker_report is not None:
        evaluation_stage.charts.extend(ranker_benchmark_charts(ranker_report, out))
        evaluation_stage.output["ranker_benchmark"] = ranker_report
    evaluation_stage.elapsed_ms = (perf_counter() - started) * 1000

    started = perf_counter()
    example, ranking_output = example_chart(data, bundle, seed_track, out)
    ranking_stage = Stage("ranking", "Ranking example", [example], output=ranking_output)
    ranking_stage.elapsed_ms = (perf_counter() - started) * 1000
    stages = [catalog_stage, feature_stage, pca_stage, playlist_stage, fusion_stage, evaluation_stage, ranking_stage]

    variance = pca.explained_variance_ratio_.sum()
    metrics = [
        ("Catalog tracks", f"{len(data):,}", f"From {audit['raw_rows']:,} source rows"),
        ("PCA components kept", str(acoustic_dims), f"{variance:.2%} of training variance"),
        ("Playlist factors available", f"{covered / len(data):.1%}", f"{covered:,} catalog tracks with a playlist vector"),
    ]
    if headline:
        metrics.append(("Embedding Hit@10", *headline))
    if ranker_report:
        direct = ranker_report["ranks"]["Track co-occurrence"]
        metrics.append(("Co-occurrence Hit@10", f"{direct['hit@10']:.1%}",
                        f"{ranker_report['eligible_playlists']:,} queries across {len(ranker_report['folds'])} folds"))
    source = f"Catalog file · {dataset.name}"
    if playlists_path:
        source += f"     Playlist file · {playlists_path.name}"
    report = {
        "source": sources,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "stages": [asdict(stage) for stage in stages],
    }
    (out / "diagnostics.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    return write_dashboard(out, stages, metrics, source)


def generate_dashboard(dataset, playlists_path, out, seed_track, ranker_results=None):
    """Render all files before publishing the self-contained dashboard."""
    out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".pipeline-", dir=out) as temporary:
        staging = Path(temporary)
        dashboard = build_dashboard(dataset, playlists_path, staging, seed_track, ranker_results)
        for chart in staging.glob("*.png"):
            chart.replace(out / chart.name)
        dashboard = dashboard.replace(out / dashboard.name)
        (staging / "diagnostics.json").replace(out / "diagnostics.json")
        return dashboard


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", nargs="?", type=Path, default=Path("dataset.csv"),
                        help="Spotify Tracks CSV or ZIP")
    parser.add_argument("--playlists", type=Path, help="Optional Spotify MPD playlist JSON")
    parser.add_argument("--out", type=Path, default=Path("run/visualizations"),
                        help="Where to write dashboard.html and the chart PNGs")
    parser.add_argument("--seed-track", help="Catalog track ID for the ranking example")
    parser.add_argument("--ranker-results", type=Path, help="Optional JSON report generated by evaluate_rankers.py")
    args = parser.parse_args()

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "text.color": "#29362e",
        "axes.labelcolor": "#39493e",
        "axes.edgecolor": "#c7d0c7",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.color": "#46544b",
        "ytick.color": "#46544b",
        "xtick.major.size": 3,
        "ytick.major.size": 0,
        "grid.color": "#e5eae5",
        "legend.frameon": False,
    })
    try:
        dashboard = generate_dashboard(args.dataset, args.playlists, args.out, args.seed_track, args.ranker_results)
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))
    print(f"Dashboard written to {dashboard.resolve()}")


if __name__ == "__main__":
    main()
