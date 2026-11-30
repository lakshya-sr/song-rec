"""Command-line entry point for training, recommendations, and serving."""
import argparse
import json
from pathlib import Path

import joblib

from catalog_filters import prepare_recommendations
from recommender import recommend, train_project


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("train")
    train.add_argument("dataset", type=Path)
    train.add_argument("--playlists", type=Path, default=None, help="Path to Spotify MPD playlist JSON")
    train.add_argument("--track-cooccurrence", action="store_true",
                       help="Include direct playlist neighbors in the experimental bundle")
    train.add_argument("--out", type=Path, default=Path("run"))
    demo = commands.add_parser("recommend")
    demo.add_argument("track_id")
    demo.add_argument("--k", type=int, default=10)
    demo.add_argument("--clean-only", action="store_true")
    demo.add_argument("--genre", default="auto", help="auto, any, or a catalog genre")
    demo.add_argument("--language", default="auto", help="auto, any, or a language code such as hi")
    api = commands.add_parser("serve")
    api.add_argument("--port", type=int, default=8000)
    for command in [demo, api]:
        command.add_argument("--bundle", type=Path, default=Path("run/song_models.joblib"))
        command.add_argument("--languages", type=Path, help="Optional CSV with track_id and language columns")
    args = parser.parse_args()
    if args.command == "train":
        if args.track_cooccurrence and (args.playlists is None or not args.playlists.is_file()):
            train.error("--track-cooccurrence requires an existing --playlists file")
        train_project(args.dataset, args.out, playlists_path=args.playlists,
                      track_cooccurrence=args.track_cooccurrence)
    else:
        bundle = joblib.load(args.bundle)
        if args.command == "serve":
            from api import serve

            serve(bundle, args.port, languages_path=args.languages)
        else:
            bundle = prepare_recommendations(bundle, args.languages)
            tracks = recommend(bundle, args.track_id, args.k, args.clean_only,
                               genre=args.genre, language=args.language)
            print(json.dumps(tracks, indent=2))


if __name__ == "__main__":
    main()
