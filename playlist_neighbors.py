"""Compute direct playlist co-occurrence scores for catalog tracks."""
import numpy as np
from sklearn.preprocessing import normalize

GENRE_BONUS = .15
REGIONAL_PRIORITY = 8.0
TRACK_BONUS = .8


def normalized_memberships(matrix):
    """Use binary membership, downweight long playlists, and normalize item columns."""
    binary = matrix.sign()
    if binary.shape[1] == 0:
        return binary.tocsr()
    weights = 1 / np.sqrt(np.maximum(binary.getnnz(axis=1), 1))
    return normalize(binary.multiply(weights[:, None]), axis=0).tocsr()


def fit_track_neighbors(matrix, track_columns, catalog_lookup):
    matched = [(column, catalog_lookup[track_id])
               for track_id, column in track_columns.items() if track_id in catalog_lookup]
    if not matched:
        return None
    columns, rows = np.asarray(matched, dtype=np.intp).T
    column_by_row = np.full(len(catalog_lookup), -1, dtype=np.intp)
    column_by_row[rows] = np.arange(len(rows))
    return {
        "membership": normalized_memberships(matrix)[:, columns].tocsc(),
        "catalog_rows": rows,
        "column_by_row": column_by_row,
    }


def track_similarity(graph, seed):
    """Align direct cosine similarities with the full serving catalog."""
    columns = graph["column_by_row"]
    similarities = np.zeros(len(columns))
    column = columns[seed]
    if column >= 0:
        membership = graph["membership"]
        scores = membership.T @ membership[:, column]
        similarities[graph["catalog_rows"]] = scores.toarray().ravel()
    return similarities


def contextual_score(base, priorities=None, cooccurrence=None):
    """Combine embedding proximity with soft genre and direct playlist evidence."""
    score = base
    if priorities is not None:
        score = score + GENRE_BONUS * (2 - priorities) + REGIONAL_PRIORITY * (priorities == 0)
    if cooccurrence is not None:
        score = score + TRACK_BONUS * cooccurrence
    return score
