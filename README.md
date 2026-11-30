# Song recommendation system

Find similar tracks from a seed song using a hybrid architecture combining acoustic feature PCA (Principal Component Analysis) and user preference Truncated SVD (Singular Value Decomposition) from the Spotify Million Playlist Dataset.

## Run locally

Use Python 3.11 or later. Place the Spotify Tracks catalog (`dataset.csv`) and the optional Spotify Million Playlist Dataset slice (`mpd.slice.0-999.json`) in the project directory. You can omit `--playlists` to train on audio features alone.

```sh
python -m pip install -r requirements.txt
python song_ml.py train dataset.csv --playlists mpd.slice.0-999.json
python song_ml.py recommend 5SuOikwiRyPMVoIQDJUgSV --k 5
python song_ml.py serve --port 8000
```

The train command writes the model bundle, figures, and statistics to `run/`. Load joblib files only from trusted sources.

```sh
curl 'http://127.0.0.1:8000/health'
curl 'http://127.0.0.1:8000/search?q=Gen+Hoshino'
curl 'http://127.0.0.1:8000/recommend?track_id=5SuOikwiRyPMVoIQDJUgSV&k=5&clean_only=true'
```

- API searches return at most 20 matches. Recommendation requests accept 1–50 results and can exclude tracks marked explicit.
- The demonstrated server binds to localhost. For production, use a hardened HTTPS service with request limits and timeouts, monitor p95 latency and error rates, version the catalog and bundle together, and roll back the pair on regression.

## Browser API console

After starting the server, open http://127.0.0.1:8000/ in your browser. Choose **GET /health**, **GET /search**, or **GET /recommend**, then send a request. Search for a track and select **Use track** to fill the recommendation request. The response panel shows the HTTP status, elapsed time, and expandable JSON.
