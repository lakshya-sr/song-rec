# Aftertone

Search for a song or artist, select a track, and discover similar music. Aftertone combines PCA on audio features with truncated SVD on Spotify playlist co-occurrence.

## Run locally

Use Python 3.11 or later. Place the Spotify Tracks catalog (`dataset.csv`) and the optional Spotify Million Playlist Dataset slice (`mpd.slice.0-999.json`) in the project directory. You can omit `--playlists` to train on audio features alone.

```sh
python3 -m pip install -r requirements.txt
python3 -m aftertone.cli train dataset.csv --playlists mpd.slice.0-999.json
python3 -m aftertone.api --port 8000
```

The train command writes the model bundle, figures, and statistics to `run/`. Load joblib files only from trusted sources.

Open <http://127.0.0.1:8000/>. Search by song or artist or choose a suggested track. Select a result to find similar songs, adjust the result count, or hide explicit tracks. Bookmark songs to keep them in the browser’s Saved view.

## Genre and language

The discovery UI prefers the seed's catalog genres. The default bundle uses embedding distance within each preference group, and a direct co-occurrence bundle uses a softer general genre preference in its ranking score. For this Spotify catalog, Indian and film-pop tags form a preference group. Repeated matching genre tags on an artist's catalog tracks can supply context for a sparsely tagged seed. Choose a specific genre for a strict tag filter or **Any genre** to use the ranker's similarity ordering across genres within the current language filter.

To enable language filtering, supply a CSV with verified `track_id,language` pairs and two- or three-letter codes such as `hi` for Hindi or `en` for English. Leave unknown tracks out of the CSV. The API can read this file with an existing model bundle.

```sh
python3 -m aftertone.api --port 3000 --languages track_languages.csv
```

With labels loaded, **Match seed language** filters results to the seed's label when available. Choosing a language directly returns only tracks labeled with that language. A strict genre or language selection can return fewer tracks than requested.

## Project structure

| Path | Responsibility |
| --- | --- |
| `aftertone/model.py`, `aftertone/filters.py`, `aftertone/playlist_neighbors.py` | Feature engineering, training, ranking, and catalog filters |
| `aftertone/api.py`, `aftertone/diagnostics.py` | HTTP endpoints, catalog search, and recommendation traces |
| `aftertone/cli.py` | Training, recommendations, and serving |
| `aftertone/evaluation.py`, `aftertone/benchmark.py`, `aftertone/dashboard.py` | Playlist evaluation, five-fold benchmarks, and dashboard generation |
| `web/discovery/`, `web/diagnostics/`, `web/dashboard/` | Browser assets grouped by interface |
| `tools/coursework_report.py` | HTML converter for the archived coursework report |
| `reports/coursework/` | Local coursework reports and their original figures |
| `run/` | Local models, charts, and evaluation outputs |

The root scripts remain available for the existing CLI commands.

## Model dashboard

```sh
python3 -m aftertone.benchmark --out run/ranker_evaluation.json
python3 -m aftertone.dashboard dataset.csv --playlists mpd.slice.0-999.json --ranker-results run/ranker_evaluation.json
```

Open `run/visualizations/dashboard.html` directly in your browser. It embeds every chart and its inference, so the HTML can be shared on its own. Individual PNGs are saved alongside it. Use `--out` to save a separate run and `--seed-track` to choose the ranking example. For an audio-only dashboard, run the generator with the catalog alone. The script fits the model stages from the input data and leaves the serving bundle in place.

The dashboard shows the engineered feature transforms and playlist evaluation. The evaluation withholds entire playlists before fitting SVD and compares audio, hybrid, and random rankings on the eligible held-out playlists. With `--ranker-results`, the dashboard also shows Hit@10 and Recall@50 from the five-fold ranking benchmark. Running `python3 -m aftertone.evaluation` against the same slice used to train a saved bundle measures in-slice performance.

## Diagnostics UI

Start the API and open <http://127.0.0.1:8000/diagnostics>. The page sends live health, search, and recommendation requests and displays their raw JSON, HTTP status, response size, browser time, and server processing time. **Recommendation trace** adds timed seed lookup, precomputed embedding values, and ranking output with distance and component charts.

Run the dashboard command above to populate the offline section with stage timings, raw outputs, and charts. The generator saves these in `run/visualizations/diagnostics.json` and the PNGs beside it. Select **Refresh pipeline results** to load a new run. Offline stage times include chart generation and describe the inputs of that run.

## API and CLI

```sh
curl 'http://127.0.0.1:8000/health'
curl 'http://127.0.0.1:8000/featured'
curl 'http://127.0.0.1:8000/search?q=Gen+Hoshino'
curl 'http://127.0.0.1:8000/recommend?track_id=5SuOikwiRyPMVoIQDJUgSV&k=5&clean_only=true'

python3 -m aftertone.cli recommend 5SuOikwiRyPMVoIQDJUgSV --k 5
```

Search returns at most 20 matches. Recommendation requests accept 1–50 results. The server binds to localhost. The original `python3 song_ml.py serve` entry point also works.

The recommendation API and diagnostics trace accept `genre=auto|any|<catalog tag>` and `language=auto|any|<code>`. Both default to `auto`. An explicit language code only returns matching labeled tracks, so a request for an unavailable label returns an empty list. `GET /catalog-filters` lists the available tags and language codes.

## Experimental track co-occurrence

Compare rankers on five disjoint playlist folds, then train an opt-in bundle in a separate directory.

```sh
python3 -m aftertone.benchmark
python3 -m aftertone.cli train dataset.csv --playlists mpd.slice.0-999.json --track-cooccurrence --out run/ranker-experiment/engineered/model
python3 -m aftertone.api --bundle run/ranker-experiment/engineered/model/song_models.joblib --port 3301
```

The experimental bundle adds direct playlist overlap to the embedding score. Automatic ranking softens the general genre preference and keeps the Indian and film-pop priority. Explicit genre and language filters still restrict the candidate pool. The benchmark writes to `run/ranker_evaluation.json`.

### Engineered audio features

PCA uses `log1p(duration_min)`, square-root instrumentalness, and sine and cosine of the log-tempo phase. For example, 80 and 160 BPM have the same tempo coordinates. Key uses sine and cosine along the circle of fifths when the catalog supplies it. Major or minor mode remains its own input. Invalid tempos and key codes become missing values for training-time imputation.
