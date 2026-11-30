"""Index catalog metadata used for genre preferences and language filters."""
import re

import numpy as np
import pandas as pd

LANGUAGE_CODE = re.compile(r"[a-z]{2,3}")
INDIAN_STYLE_TAGS = ("indian", "pop-film")


class CatalogFilters:
    def __init__(self, catalog):
        self.tags = catalog.track_genre.reset_index(drop=True).str.casefold().str.split("|")
        tags = self.tags.explode()
        self.genres = {tag: rows.index.to_numpy() for tag, rows in tags.groupby(tags) if tag}
        self.languages = (
            catalog.language.fillna("").reset_index(drop=True).str.strip().str.casefold().to_numpy()
            if "language" in catalog else np.full(len(catalog), "")
        )
        self.language_codes = sorted(set(self.languages) - {""})
        self.indian_style = np.zeros(len(catalog), dtype=bool)
        for tag in INDIAN_STYLE_TAGS:
            if tag in self.genres:
                self.indian_style[self.genres[tag]] = True
        self.indian_seed = self.indian_style.copy()
        if self.indian_style.any():
            credits = catalog.artists.reset_index(drop=True).str.casefold().str.split(";").explode().str.strip()
            totals = credits.value_counts()
            tagged = credits[self.indian_style[credits.index]].value_counts()
            # Use repeated catalog evidence to compensate for weak or incorrect seed tags.
            trusted_artists = tagged[(tagged >= 3) & (tagged / totals.reindex(tagged.index) >= .5)].index
            self.indian_seed[credits[credits.isin(trusted_artists)].index] = True

    def selection(self, seed, genre, language):
        genre = genre.strip().casefold()
        language = language.strip().casefold()
        if genre not in {"auto", "any"} and genre not in self.genres:
            raise ValueError("Unknown genre. Choose auto, any, or a catalog genre.")
        if language not in {"auto", "any"} and not LANGUAGE_CODE.fullmatch(language):
            raise ValueError("Use auto, any, or a language code such as hi or en.")

        target_language = self.languages[seed] if language == "auto" else language
        eligible = (self.languages == target_language
                    if target_language and language != "any" else np.ones(len(self.tags), dtype=bool))
        priorities = None
        if genre == "auto":
            priorities = np.full(len(self.tags), 2, dtype=np.int8)
            for tag in self.tags.iat[seed]:
                if tag in self.genres:
                    priorities[self.genres[tag]] = 1
            if self.indian_seed[seed]:
                priorities[self.indian_style] = 0
        elif genre != "any":
            selected = np.zeros(len(self.tags), dtype=bool)
            selected[self.genres[genre]] = True
            eligible &= selected
        return eligible, priorities


def prepare_recommendations(bundle, languages_path=None):
    """Attach optional language labels at startup without retraining the model."""
    catalog = bundle["catalog"]
    if languages_path is not None:
        labels = pd.read_csv(languages_path, dtype=str, keep_default_na=False)
        if not {"track_id", "language"}.issubset(labels.columns):
            raise ValueError("Language CSV must have track_id and language columns.")
        ids = labels.track_id.str.strip()
        codes = labels.language.str.strip().str.casefold()
        if ids.eq("").any() or not codes.str.fullmatch(LANGUAGE_CODE).all():
            raise ValueError("Each language label requires a track ID and a code such as hi or en.")
        pairs = pd.DataFrame({"track_id": ids, "language": codes}).drop_duplicates()
        if pairs.track_id.duplicated().any():
            raise ValueError("Language CSV has conflicting labels for the same track ID.")
        catalog = catalog.assign(language=catalog.track_id.map(pairs.set_index("track_id").language))
    return dict(bundle, catalog=catalog, catalog_filters=CatalogFilters(catalog))
