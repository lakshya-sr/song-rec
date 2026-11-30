"""Serve the recommendation API and the static web app."""
import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import re
from time import perf_counter
from urllib.parse import parse_qs, urlsplit

import joblib
import numpy as np

from .filters import prepare_recommendations
from .diagnostics import PIPELINE_DIR, elapsed_ms, read_pipeline, recommend_trace
from .model import recommend

TRACK_FIELDS = ["track_id", "track_name", "artists", "track_genre"]
FEATURED_IDS = (
    "6GyFP1nfCDB8lbD2bG0Hq9",  # Midnight City, M83
    "3FtYbEfBqAlGO46NUDQSAt",  # Electric Feel, MGMT
    "7hDVYcQq6MxkdJGweuCtl9",  # ocean eyes, Billie Eilish
    "3xKsf9qdS1CyvXSMEid6g8",  # Pink + White, Frank Ocean
)
WEB_ASSETS = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/styles.css": ("styles.css", "text/css; charset=utf-8"),
    "/app.js": ("app.js", "text/javascript; charset=utf-8"),
    "/assets/icon.svg": ("assets/icon.svg", "image/svg+xml"),
    "/assets/vinyl.webp": ("assets/vinyl.webp", "image/webp"),
    "/assets/track-art.webp": ("assets/track-art.webp", "image/webp"),
}
DIAGNOSTIC_ASSETS = {
    "/diagnostics": ("index.html", "text/html; charset=utf-8"),
    "/diagnostics/": ("index.html", "text/html; charset=utf-8"),
    "/diagnostics/style.css": ("style.css", "text/css; charset=utf-8"),
    "/diagnostics/app.js": ("app.js", "text/javascript; charset=utf-8"),
}
PIPELINE_CHART = re.compile(r"/diagnostics/charts/([a-z0-9-]+\.png)")


def serve(bundle, port, *, languages_path=None):
    """Load the search index and static files once for a read-only service."""
    bundle = prepare_recommendations(bundle, languages_path)
    catalog = bundle["catalog"]
    filters = bundle["catalog_filters"]
    fields = TRACK_FIELDS + (["language"] if "language" in catalog else [])
    titles = catalog.track_name.str.casefold()
    artists = catalog.artists.str.casefold()
    searchable = titles + " " + artists
    featured_indices = [bundle["lookup"][track_id] for track_id in FEATURED_IDS
                        if track_id in bundle["lookup"]]
    featured = json.loads(catalog.iloc[featured_indices][fields].to_json(orient="records"))
    root = Path(__file__).resolve().parents[1] / "web"
    assets = {}
    for directory, routes in (("discovery", WEB_ASSETS), ("diagnostics", DIAGNOSTIC_ASSETS)):
        for route, (filename, content_type) in routes.items():
            path = root / directory / filename
            if path.is_file():
                assets[route] = (path.read_bytes(), content_type)

    def search(query):
        term = query.strip().casefold()
        if not 1 <= len(term) <= 120:
            raise ValueError("q must be between 1 and 120 characters.")

        matches = np.flatnonzero(searchable.str.contains(term, regex=False).to_numpy())
        matched_titles = titles.iloc[matches]
        matched_artists = artists.iloc[matches]
        priority = np.select(
            [matched_titles.eq(term), matched_artists.eq(term),
             matched_titles.str.startswith(term), matched_artists.str.startswith(term)],
            [0, 1, 2, 3],
            default=4,
        )
        picks = matches[np.argsort(priority, kind="stable")[:20]]
        return json.loads(catalog.iloc[picks][fields].to_json(orient="records"))

    class Handler(BaseHTTPRequestHandler):
        def respond(self, status, content_type, body, *, duration=None, no_store=False):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            if duration is not None:
                self.send_header("Server-Timing", f"application;dur={duration}")
            if no_store:
                self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            start = perf_counter()
            url = urlsplit(self.path)
            if url.path in assets:
                body, content_type = assets[url.path]
                self.respond(200, content_type, body)
                return
            if chart_match := PIPELINE_CHART.fullmatch(url.path):
                try:
                    chart = (PIPELINE_DIR / chart_match[1]).read_bytes()
                except FileNotFoundError:
                    self.send_error(404, "Pipeline chart not found")
                else:
                    self.respond(200, "image/png", chart, no_store=True)
                return

            query = parse_qs(url.query, keep_blank_values=True)
            status = 200
            try:
                if url.path == "/health":
                    result = {"status": "ok", "tracks": len(catalog)}
                elif url.path == "/featured":
                    result = featured
                elif url.path == "/catalog-filters":
                    result = {"genres": sorted(filters.genres), "languages": filters.language_codes}
                elif url.path == "/search":
                    result = search(query.get("q", [""])[0])
                elif url.path == "/diagnostics/pipeline":
                    result = read_pipeline()
                elif url.path in {"/recommend", "/diagnostics/trace"}:
                    clean_only = query.get("clean_only", ["false"])[0].lower()
                    if clean_only not in {"true", "false"}:
                        raise ValueError("clean_only must be true or false.")
                    try:
                        count = int(query.get("k", ["10"])[0])
                    except ValueError:
                        raise ValueError("k must be an integer between 1 and 50.") from None
                    operation = recommend if url.path == "/recommend" else recommend_trace
                    result = operation(bundle, query.get("track_id", [""])[0],
                                       count, clean_only == "true",
                                       genre=query.get("genre", ["auto"])[0],
                                       language=query.get("language", ["auto"])[0])
                else:
                    status, result = 404, {"error": "Use /health, /featured, /search, or /recommend."}
            except FileNotFoundError:
                status, result = 404, {"error": "Generate the pipeline report with visualize_pipeline.py."}
            except ValueError as error:
                status, result = 400, {"error": str(error)}

            body = json.dumps(result).encode()
            self.respond(status, "application/json; charset=utf-8", body, duration=elapsed_ms(start))

    with ThreadingHTTPServer(("127.0.0.1", port), Handler) as server:
        print(f"Song recommender listening at http://127.0.0.1:{server.server_port}", flush=True)
        server.serve_forever()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--bundle", type=Path, default=Path("run/song_models.joblib"))
    parser.add_argument("--languages", type=Path, help="Optional CSV with track_id and language columns")
    args = parser.parse_args()
    if not args.bundle.is_file():
        parser.error(f"Model bundle missing at {args.bundle}. Train it with song_ml.py train.")
    try:
        serve(joblib.load(args.bundle), args.port, languages_path=args.languages)
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
