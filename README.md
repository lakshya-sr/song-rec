# Song recommendation system

Find similar tracks from a seed song using a hybrid architecture combining acoustic feature PCA (Principal Component Analysis) and user preference Truncated SVD (Singular Value Decomposition) from the Spotify Million Playlist Dataset.

## Run locally

Use Python 3.11 or later. The dataset.csv can be passed to the training command along with user playlists.

```sh
python -m pip install -r requirements.txt
python song_ml.py train dataset.csv --playlists mpd.slice.0-999.json
python song_ml.py recommend 5SuOikwiRyPMVoIQDJUgSV --k 5
python song_ml.py serve --port 8000
```

The package includes the evaluated bundle and outputs in run/. The train command regenerates them. Load joblib files only from trusted sources.

```sh
curl 'http://127.0.0.1:8000/health'
curl 'http://127.0.0.1:8000/search?q=Gen+Hoshino'
curl 'http://127.0.0.1:8000/recommend?track_id=5SuOikwiRyPMVoIQDJUgSV&k=5&clean_only=true'
```

- Figures, extended statistics, and raw API responses are in run/.
- API searches return at most 20 matches. Recommendation requests accept 1–50 results and can exclude tracks marked explicit.
- The demonstrated server binds to localhost. For production, use a hardened HTTPS service with request limits and timeouts, monitor p95 latency and error rates, version the catalog and bundle together, and roll back the pair on regression.

## Browser API console

After starting the server, open http://127.0.0.1:8000/ in your browser. Choose **GET /health**, **GET /search**, or **GET /recommend**, then send a request. Search for a track and select **Use track** to fill the recommendation request. The response panel shows the HTTP status, elapsed time, and expandable JSON.
