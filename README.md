# Aftertone

Search for a song or artist, select a track, and discover similar music. Aftertone combines PCA on audio features with truncated SVD on Spotify playlist co-occurrence.

## Run locally

Use Python 3.11 or later. Place the Spotify Tracks catalog (`dataset.csv`) and the optional Spotify Million Playlist Dataset slice (`mpd.slice.0-999.json`) in the project directory. You can omit `--playlists` to train on audio features alone.

```sh
python -m pip install -r requirements.txt
python song_ml.py train dataset.csv --playlists mpd.slice.0-999.json
python api.py --port 8000
```

The train command writes the model bundle, figures, and statistics to `run/`. Load joblib files only from trusted sources.

Open <http://127.0.0.1:8000/>. Search by song or artist or choose a suggested track. Select a result to find similar songs, adjust the result count, or hide explicit tracks. Bookmark songs to keep them in the browser’s Saved view.

## Genre and language

The discovery UI prefers the seed's catalog genres, then uses embedding distance within each preference group. For this Spotify catalog, Indian and film-pop tags form a preference group. Repeated matching genre tags on an artist's catalog tracks can supply context for a sparsely tagged seed. Choose a specific genre for a strict tag filter or **Any genre** for embedding-only ordering within the current language filter.

To enable language filtering, supply a CSV with verified `track_id,language` pairs and two- or three-letter codes such as `hi` for Hindi or `en` for English. Leave unknown tracks out of the CSV. The API can read this file with an existing model bundle.

```sh
python3 api.py --port 3000 --languages track_languages.csv
```

With labels loaded, **Match seed language** filters results to the seed's label when available. Choosing a language directly returns only tracks labeled with that language. A strict genre or language selection can return fewer tracks than requested.

## Project structure

| Path | Responsibility |
| --- | --- |
| `web/` | Browser UI, styles, and artwork |
| `diagnostics/` | Plain browser interface for inspecting live requests and offline stages |
| `api.py` | HTTP endpoints, catalog search, and static file serving |
| `recommender.py` | Feature engineering, model training, and recommendation ranking |
| `song_ml.py` | Command-line entry point for training, recommendations, and serving |
| `evaluate_mpd.py` | Offline playlist evaluation |
| `visualize_pipeline.py` | Generates the pipeline dashboard and its chart PNGs |

## Model dashboard

```sh
python3 visualize_pipeline.py dataset.csv --playlists mpd.slice.0-999.json
```

Open `run/visualizations/dashboard.html` directly in your browser. It embeds every chart and its inference, so the HTML can be shared on its own. Individual PNGs are saved alongside it. Use `--out` to save a separate run and `--seed-track` to choose the ranking example. Omit `--playlists` for an audio-only dashboard. The script fits the model stages from the input data and leaves the serving bundle in place.

The dashboard evaluates the embedding ranker. The catalog evaluation measures how often embedding neighbors share a genre tag. The playlist evaluation withholds entire playlists before fitting SVD and compares audio, hybrid, and random rankings on the eligible held-out playlists. Running `evaluate_mpd.py` against the same slice used to train a saved bundle measures in-slice performance.

## Diagnostics UI

Start the API and open <http://127.0.0.1:8000/diagnostics>. The page sends live health, search, and recommendation requests and displays their raw JSON, HTTP status, response size, browser time, and server processing time. **Recommendation trace** adds timed seed lookup, precomputed embedding values, and ranking output with distance and component charts.

Run the dashboard command above to populate the offline section with stage timings, raw outputs, and charts. The generator saves these in `run/visualizations/diagnostics.json` and the PNGs beside it. Select **Refresh pipeline results** to load a new run. Offline stage times include chart generation and describe the inputs of that run.

## API and CLI

```sh
curl 'http://127.0.0.1:8000/health'
curl 'http://127.0.0.1:8000/featured'
curl 'http://127.0.0.1:8000/search?q=Gen+Hoshino'
curl 'http://127.0.0.1:8000/recommend?track_id=5SuOikwiRyPMVoIQDJUgSV&k=5&clean_only=true'

python song_ml.py recommend 5SuOikwiRyPMVoIQDJUgSV --k 5
```

Search returns at most 20 matches. Recommendation requests accept 1–50 results. The server binds to localhost. The original `python song_ml.py serve` entry point also works.

The recommendation API and diagnostics trace accept `genre=auto|any|<catalog tag>` and `language=auto|any|<code>`. Both default to `auto`. An explicit language code only returns matching labeled tracks, so a request for an unavailable label returns an empty list. `GET /catalog-filters` lists the available tags and language codes.
