# Song recommendation system

Find similar tracks from a seed song using PCA and nearest-neighbor ranking. Two supervised models provide a probability of popularity ≥60 and an estimated popularity score out of 100.

## Run locally

Use Python 3.11 or later. The original uploaded ZIP or its extracted dataset.csv can be passed to the training command.

```sh
python -m pip install -r requirements.txt
python song_ml.py train 'archive(1).zip'
python song_ml.py recommend 5SuOikwiRyPMVoIQDJUgSV --k 5
python song_ml.py serve --port 8000
```

The package includes the evaluated bundle and outputs in run/. The train command regenerates them. Load joblib files only from trusted sources.

```sh
curl 'http://127.0.0.1:8000/health'
curl 'http://127.0.0.1:8000/search?q=Gen+Hoshino'
curl 'http://127.0.0.1:8000/recommend?track_id=5SuOikwiRyPMVoIQDJUgSV&k=5&clean_only=true'
```

- Section A–I evidence and a source listing appear in Practical_Submission.pdf. Presentation_Report.pdf is the standalone report for the presentation/report submission.
- Figures, extended statistics, CV grids, raw API responses and model metrics are in run/.
- API searches return at most 20 matches. Recommendation requests accept 1–50 results and can exclude tracks marked explicit.
- The demonstrated server binds to localhost. For production, use a hardened HTTPS service with request limits and timeouts, monitor p95 latency and error rates, version the catalog and bundle together, and roll back the pair on regression. Each query currently scans and sorts the catalog. For larger catalogs, batch the distance computations, select the top k without sorting every candidate, and cache frequent seeds.
- Track-level splitting tests generalization to unseen IDs. Different versions of a recording or tracks by the same artist can still cross splits. User preferences and future popularity require separate validation data.

## Browser API console

After starting the server, open http://127.0.0.1:8000/ in your browser. Choose **GET /health**, **GET /search**, or **GET /recommend**, then send a request. Search for a track and select **Use track** to fill the recommendation request. The response panel shows the HTTP status, elapsed time, and expandable JSON.

The browser assets are served by the same Python process as the JSON endpoints. Keep the web/ folder beside song_ml.py. The API console ZIP includes the trained bundle and runs without retraining. To retrain, download the original dataset ZIP separately from the project downloads Page.
