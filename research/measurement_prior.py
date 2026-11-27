"""Geometry regression for the four-measurement input mode."""

import numpy as np

FIELDS = ("a", "c", "n", "o")


def features(measurements):
    return np.asarray([measurements[disc][key] for disc in ("L3_L4", "L4_L5") for key in FIELDS],
                      dtype=float)


def vectors(data, prefix=()):
    for key in sorted(data):
        value = data[key]
        path = (*prefix, key)
        if isinstance(value, dict):
            yield from vectors(value, path)
        elif path != ("version",):
            yield path, np.atleast_1d(np.asarray(value, dtype=float)), isinstance(value, list)


def fit(rows):
    """Strongly regularized cohort geometry prior, with no mechanical outcomes."""
    x = np.stack([features(row["measurements"]) for row in rows])
    basis = list(vectors(rows[0]["landmarks"]))
    y = np.stack([np.concatenate([item[1] for item in vectors(row["landmarks"])]) for row in rows])
    average, scale = x.mean(axis=0), np.maximum(x.std(axis=0), .5)
    mean = y.mean(axis=0)
    x = (x - average) / scale
    penalty = len(rows)
    weights = np.linalg.solve(x.T @ x + penalty * np.eye(x.shape[1]), x.T @ (y - mean))
    return {"version": 1, "feature_order": [f"{level}/{key}" for level in ("L3_L4", "L4_L5")
                                              for key in FIELDS],
            "feature_mean_mm": average.tolist(), "feature_scale_mm": scale.tolist(),
            "mean_geometry": mean.tolist(), "weights": weights.tolist(),
            "structure": [[path, len(value), is_list] for path, value, is_list in basis]}


def predict(measurements, profile):
    if profile["version"] != 1:
        raise ValueError("Unsupported geometry prior version")
    x = features(measurements)
    normalized = (x - profile["feature_mean_mm"]) / profile["feature_scale_mm"]
    values = np.asarray(profile["mean_geometry"]) + normalized @ np.asarray(profile["weights"])
    out = {"version": 1}
    start = 0
    for path, length, is_list in profile["structure"]:
        destination = out
        for key in path[:-1]:
            destination = destination.setdefault(key, {})
        part = values[start:start+length]
        destination[path[-1]] = part.tolist() if is_list else float(part[0])
        start += length
    return out
