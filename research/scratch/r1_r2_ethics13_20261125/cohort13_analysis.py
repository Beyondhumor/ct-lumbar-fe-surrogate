"""Recompute manuscript evidence using only the 13 ethics-approved patients."""

from __future__ import annotations

import csv
import os
import os
import os
import json
import time
import warnings
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler


W = Path('external_data/医学影像-力学项目攻坚')
BASE = Path(os.environ.get("LUMBAR_RESEARCH_DATA", str(Path(__file__).resolve().parents[2])))
R = Path(__file__).resolve().parent
APPROVED = [
    "P04",
    "P05",
    "P06",
    "P07",
    "P08",
    "P09",
    "P11",
    "P17",
    "P19",
    "P22",
    "P25",
    "P26",
    "P28",
]
LEVELS = ("L3_L4", "L4_L5")
MOTIONS = ("standing", "flexion", "extension", "left_bending", "right_bending")
METRICS = (
    ("af_posterior_peak_vm_mpa", "AF stress", "MPa"),
    ("np_peak_vm_mpa", "NP stress", "MPa"),
    ("np_mean_compression_mpa", "NP compression", "MPa"),
    ("af_posterior_peak_principal_pct", "AF strain", "pp"),
    ("posterior_bulge_mm", "Posterior bulge", "mm"),
    ("facet_compression_n", "Facet force", "N"),
)
NONNEGATIVE = {
    "ROM_deg",
    "posterior_bulge_mm",
    "af_posterior_peak_vm_mpa",
    "np_peak_vm_mpa",
    "facet_compression_n",
}


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value):
    path.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )


def selected_cases(payload):
    return {case: payload["cases"][case] for case in APPROVED}


def metric_errors(reference, prediction, suffix):
    errors = []
    for case in APPROVED:
        for level in LEVELS:
            for motion in MOTIONS:
                key = f"{level}/study_{motion}/{suffix}"
                errors.append(float(prediction[case][key]) - float(reference[case][key]))
    return np.asarray(errors)


def metric_summary(errors):
    absolute = np.abs(errors)
    return {
        "MAE": float(absolute.mean()),
        "P95": float(np.quantile(absolute, 0.95)),
        "RMSE": float(np.sqrt(np.mean(errors**2))),
        "bias": float(errors.mean()),
        "n": int(errors.size),
    }


def bootstrap_reduction(reference, baseline, updated, suffix, seed=20261125, repeats=20000):
    rng = np.random.default_rng(seed)
    base_abs, updated_abs = [], []
    for case in APPROVED:
        base_values, updated_values = [], []
        for level in LEVELS:
            for motion in MOTIONS:
                key = f"{level}/study_{motion}/{suffix}"
                truth = float(reference[case][key])
                base_values.append(abs(float(baseline[case][key]) - truth))
                updated_values.append(abs(float(updated[case][key]) - truth))
        base_abs.append(np.mean(base_values))
        updated_abs.append(np.mean(updated_values))
    base_abs = np.asarray(base_abs)
    updated_abs = np.asarray(updated_abs)
    bootstrap = rng.integers(0, len(APPROVED), size=(repeats, len(APPROVED)))
    reductions = (base_abs - updated_abs)[bootstrap].mean(axis=1)
    return {
        "MAE_reduction": float(base_abs.mean() - updated_abs.mean()),
        "relative_MAE_reduction": float(1.0 - updated_abs.mean() / base_abs.mean()),
        "CI95": np.quantile(reductions, [0.025, 0.975]).tolist(),
    }


def paired_analysis():
    paired = selected_cases(load_json(BASE / "validation_14.json"))
    four = load_json(BASE / "validation_measurements_only.json")[
        "leave_one_case_out"
    ]["predictions"]
    four = {case: four[case] for case in APPROVED}

    result = {
        "approved_cases": APPROVED,
        "n_patients": len(APPROVED),
        "n_pairs_per_endpoint": len(APPROVED) * len(LEVELS) * len(MOTIONS),
        "metrics": {},
    }
    rows = []
    for index, (suffix, label, unit) in enumerate(METRICS):
        ref = {case: paired[case]["own_ct"] for case in APPROVED}
        dhi = {case: paired[case]["dhi_reference"] for case in APPROVED}
        landmark = {case: paired[case]["landmark_reference"] for case in APPROVED}
        four_error = metric_errors(ref, four, suffix)
        dhi_error = metric_errors(ref, dhi, suffix)
        landmark_error = metric_errors(ref, landmark, suffix)
        result["metrics"][suffix] = {
            "label": label,
            "unit": unit,
            "four_measurement": metric_summary(four_error),
            "dhi_only": metric_summary(dhi_error),
            "landmark": metric_summary(landmark_error),
            "landmark_vs_dhi_bootstrap": bootstrap_reduction(
                ref, dhi, landmark, suffix, seed=20261125 + index
            ),
        }
        for case_index, case in enumerate(APPROVED):
            for level in LEVELS:
                for motion in MOTIONS:
                    key = f"{level}/study_{motion}/{suffix}"
                    truth = float(paired[case]["own_ct"][key])
                    rows.append(
                        {
                            "case": case,
                            "level": level,
                            "motion": motion,
                            "metric": suffix,
                            "reference": truth,
                            "four_measurement": float(four[case][key]),
                            "dhi_only": float(paired[case]["dhi_reference"][key]),
                            "landmark": float(paired[case]["landmark_reference"][key]),
                        }
                    )
    with (R / "paired13_details.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    write_json(R / "paired13_summary.json", result)
    return result


def cohort_analysis():
    paired = selected_cases(load_json(BASE / "validation_14.json"))
    metadata = {
        f"P{row['case_id']:02d}": row
        for row in load_json(BASE / "scratch/q3_revision/cohort_metadata.json")
        if f"P{row['case_id']:02d}" in APPROVED
    }
    ages = np.asarray([int(metadata[case]["series"][0]["age_dicom"].rstrip("Y")) for case in APPROVED])
    sexes = [metadata[case]["series"][0]["sex_dicom"] for case in APPROVED]
    spacings = [
        float(metadata[case]["series"][0]["pixel_spacing_mm"][0]) for case in APPROVED
    ]
    slices = [int(metadata[case]["series"][0]["slices"]) for case in APPROVED]
    measurements = {}
    for level in LEVELS:
        values = []
        for case in APPROVED:
            row = paired[case]["measurements"][level]
            values.append(
                {
                    "a": float(row["a"]),
                    "c": float(row["c"]),
                    "n": float(row["n"]),
                    "o": float(row["o"]),
                    "DHI": float((row["a"] + row["c"]) / (row["n"] + row["o"])),
                }
            )
        measurements[level] = {
            key: {
                "mean": float(np.mean([value[key] for value in values])),
                "sd": float(np.std([value[key] for value in values], ddof=1)),
                "min": float(np.min([value[key] for value in values])),
                "max": float(np.max([value[key] for value in values])),
            }
            for key in ("a", "c", "n", "o", "DHI")
        }
    result = {
        "n": len(APPROVED),
        "sex": {
            "female": sexes.count("F"),
            "male": sexes.count("M"),
        },
        "age_years": {
            "mean": float(ages.mean()),
            "sd": float(ages.std(ddof=1)),
            "median": float(np.median(ages)),
            "min": int(ages.min()),
            "max": int(ages.max()),
        },
        "pixel_spacing_mm": [min(spacings), max(spacings)],
        "slice_count": [min(slices), max(slices)],
        "measurements": measurements,
    }
    write_json(R / "cohort13_summary.json", result)
    return result


def dhi_associations():
    paired = selected_cases(load_json(BASE / "validation_14.json"))
    tests = []
    for level in LEVELS:
        x = np.asarray(
            [
                (
                    paired[case]["measurements"][level]["a"]
                    + paired[case]["measurements"][level]["c"]
                )
                / (
                    paired[case]["measurements"][level]["n"]
                    + paired[case]["measurements"][level]["o"]
                )
                for case in APPROVED
            ]
        )
        for suffix, label, _ in METRICS:
            key = f"{level}/study_summary/{suffix}"
            y = np.asarray([paired[case]["own_ct"][key] for case in APPROVED])
            rho, p = spearmanr(x, y)
            tests.append(
                {
                    "level": level,
                    "metric": suffix,
                    "label": label,
                    "rho": float(rho),
                    "p": float(p),
                }
            )
    order = np.argsort([item["p"] for item in tests])
    q = np.empty(len(tests))
    running = 1.0
    for rank in range(len(tests) - 1, -1, -1):
        index = int(order[rank])
        running = min(running, tests[index]["p"] * len(tests) / (rank + 1))
        q[index] = running
    for item, value in zip(tests, q):
        item["q_BH"] = float(value)
    result = {
        "n_patients": len(APPROVED),
        "method": "Spearman correlation with patient-level values; Benjamini-Hochberg across 14 DHI-endpoint tests",
        "tests": tests,
    }
    write_json(R / "dhi13_associations.json", result)
    return result


def curved_analysis():
    source = load_json(BASE / "scratch/evidence_revision/curved_cases.json")
    rows = [
        row for row in source if row.get("case") in APPROVED and row.get("status") == "ok"
    ]
    parent = selected_cases(load_json(BASE / "validation_14.json"))
    rng = np.random.default_rng(20261125)
    result = {
        "approved_attempted": len(APPROVED),
        "valid": len(rows),
        "cases": [row["case"] for row in rows],
        "excluded": [
            row["case"]
            for row in source
            if row.get("case") in APPROVED and row.get("status") != "ok"
        ],
        "metrics": {},
    }
    for suffix, label, unit in METRICS:
        heads = [
            key
            for key in rows[0]["reference"]
            if key.endswith("/" + suffix) and "_summary/" not in key
        ]
        reference = np.asarray(
            [[float(row["reference"][key]) for key in heads] for row in rows]
        )
        parametric = np.asarray(
            [[float(row["parametric"][key]) for key in heads] for row in rows]
        )
        dhi = np.asarray(
            [
                [
                    float(parent[row["case"]]["dhi_reference"][key])
                    for key in heads
                ]
                for row in rows
            ]
        )
        p_abs = np.abs(parametric - reference)
        d_abs = np.abs(dhi - reference)
        patient_reduction = d_abs.mean(axis=1) - p_abs.mean(axis=1)
        bootstrap = rng.integers(0, len(rows), size=(20000, len(rows)))
        reductions = patient_reduction[bootstrap].mean(axis=1)
        result["metrics"][suffix] = {
            "label": label,
            "unit": unit,
            "DHI_MAE": float(d_abs.mean()),
            "DHI_P95": float(np.quantile(d_abs, 0.95)),
            "landmark_MAE": float(p_abs.mean()),
            "landmark_P95": float(np.quantile(p_abs, 0.95)),
            "MAE_reduction": float(d_abs.mean() - p_abs.mean()),
            "relative_MAE_reduction": float(1.0 - p_abs.mean() / d_abs.mean()),
            "CI95": np.quantile(reductions, [0.025, 0.975]).tolist(),
            "n_directional": int(p_abs.size),
        }
    geometry = [value for row in rows for value in row["geometry"].values()]
    result["geometry_RMS_range_mm"] = [
        min(float(value["centered_node_RMS_mm"]) for value in geometry),
        max(float(value["centered_node_RMS_mm"]) for value in geometry),
    ]
    result["geometry_max_range_mm"] = [
        min(float(value["centered_node_max_mm"]) for value in geometry),
        max(float(value["centered_node_max_mm"]) for value in geometry),
    ]
    write_json(R / "curved13_summary.json", result)
    return result


def posterior_process(prediction, heads):
    prediction = np.asarray(prediction, dtype=float).copy()
    columns = {head: index for index, head in enumerate(heads)}
    for head, index in columns.items():
        if head.rsplit("/", 1)[-1] in NONNEGATIVE:
            prediction[:, index] = np.maximum(prediction[:, index], 0.0)
    for level in LEVELS:
        for protocol in ("rom", "study"):
            target = columns[f"{level}/{protocol}_summary/sROM_deg"]
            prediction[:, target] = sum(
                prediction[:, columns[f"{level}/{protocol}_{motion}/ROM_deg"]]
                for motion in ("flexion", "extension")
            )
        for suffix, _, _ in METRICS:
            target = columns[f"{level}/study_summary/{suffix}"]
            source = [
                index
                for head, index in columns.items()
                if head.startswith(level + "/study_")
                and "/study_summary/" not in head
                and head.endswith("/" + suffix)
            ]
            prediction[:, target] = prediction[:, source].max(axis=1)
    return prediction


def candidate_configs():
    configs = []
    for alpha in (0.001, 0.01, 0.1, 1, 10, 100):
        configs.append((f"ridge_{alpha}", make_pipeline(StandardScaler(), Ridge(alpha=alpha))))
    for degree in (2, 3):
        for components in (4, 8, 12):
            for alpha in (0.01, 1, 100):
                configs.append(
                    (
                        f"poly{degree}_pca{components}_{alpha}",
                        make_pipeline(
                            StandardScaler(),
                            PCA(components),
                            PolynomialFeatures(degree),
                            Ridge(alpha=alpha),
                        ),
                    )
                )
    for gamma in (0.001, 0.01, 0.1):
        for alpha in (0.0001, 0.01, 1):
            configs.append(
                (
                    f"rbf_{gamma}_{alpha}",
                    make_pipeline(
                        StandardScaler(),
                        KernelRidge(alpha=alpha, gamma=gamma, kernel="rbf"),
                    ),
                )
            )
    for length in (2, 5, 10):
        configs.append(
            (
                f"matern_{length}",
                make_pipeline(
                    StandardScaler(),
                    GaussianProcessRegressor(
                        kernel=Matern(
                            length_scale=length,
                            nu=2.5,
                            length_scale_bounds="fixed",
                        ),
                        optimizer=None,
                        normalize_y=True,
                        alpha=1e-5,
                    ),
                ),
            )
        )
    return configs


def fit_select(x_train, y_train, x_valid, y_valid):
    models = {}
    predictions = []
    names = []
    for name, model in candidate_configs():
        model.fit(x_train, y_train)
        models[name] = model
        predictions.append(model.predict(x_valid))
        names.append(name)
    losses = np.stack(
        [np.mean((prediction - y_valid) ** 2, axis=0) for prediction in predictions]
    )
    selected = [names[int(index)] for index in np.argmin(losses, axis=0)]
    return selected, models


def evaluate_metric_errors(truth, prediction, heads):
    result = {}
    for suffix, label, unit in METRICS:
        columns = [
            index
            for index, head in enumerate(heads)
            if head.endswith("/" + suffix) and "_summary/" not in head
        ]
        errors = (prediction[:, columns] - truth[:, columns]).ravel()
        result[suffix] = {
            "label": label,
            "unit": unit,
            **metric_summary(errors),
        }
    return result


def aggregate_metric_errors(errors_by_metric):
    output = {}
    for suffix, _, _ in METRICS:
        absolute = []
        for fold in errors_by_metric:
            absolute.extend(abs(value) for value in fold[suffix]["_raw"])
        errors = np.asarray(
            [
                value * np.sign(value)
                for value in absolute
            ]
        )
        # _raw contains values, not absolute errors. Rebuild from full records below.
        output[suffix] = None
    return output


def load_surrogate_data():
    label_paths = sorted((BASE / "scratch/cmpb_revision/labels").glob("*.json"))
    records = []
    heads = None
    for path in label_paths:
        row = load_json(path)
        if row["case"] not in APPROVED:
            continue
        heads = sorted(row["outputs"]) if heads is None else heads
        records.append(row)
    x = np.asarray([row["features"] for row in records], dtype=float)
    y = np.asarray(
        [[float(row["outputs"][head]) for head in heads] for row in records],
        dtype=float,
    )
    cases = np.asarray([row["case"] for row in records])
    inputs = [row["inputs"] for row in records]
    return records, x, y, heads, cases, inputs


def baseline_mask(records, inputs):
    result = np.zeros(len(records), dtype=bool)
    for case in APPROVED:
        case_indices = [index for index, row in enumerate(records) if row["case"] == case]
        patient_inputs = {
            key: float(value)
            for key, value in next(
                row["inputs"] for row in records if row["case"] == case
            ).items()
        }
        # The generated batches include one exact patient baseline state.
        best = min(
            case_indices,
            key=lambda index: max(
                abs(float(inputs[index][key]) - value)
                / max(abs(value), 1e-12)
                for key, value in patient_inputs.items()
            ),
        )
        result[best] = True
    return result


def lopo_fold(held_out, x, y, heads, cases, baseline):
    warnings.filterwarnings("ignore")
    train_cases = [case for case in APPROVED if case != held_out]
    validation_indices = []
    train_indices = []
    for offset, case in enumerate(train_cases):
        indices = np.flatnonzero(cases == case).tolist()
        validation_index = indices[(offset + APPROVED.index(held_out)) % len(indices)]
        validation_indices.append(validation_index)
        train_indices.extend(index for index in indices if index != validation_index)
    train_indices = np.asarray(train_indices, dtype=int)
    validation_indices = np.asarray(validation_indices, dtype=int)
    selected, candidates = fit_select(
        x[train_indices],
        y[train_indices],
        x[validation_indices],
        y[validation_indices],
    )
    final_models = {}
    outer_indices = np.flatnonzero(cases != held_out)
    for name in sorted(set(selected)):
        model = candidates[name]
        model.fit(x[outer_indices], y[outer_indices])
        final_models[name] = model
    test_indices = np.flatnonzero(cases == held_out)
    predictions = np.column_stack(
        [
            final_models[name].predict(x[test_indices])[:, column]
            for column, name in enumerate(selected)
        ]
    )
    predictions = posterior_process(predictions, heads)
    base_in_test = baseline[test_indices]
    result = {
        "held_out": held_out,
        "test_designs": int(test_indices.size),
        "selected_counts": dict(Counter(selected)),
        "all_states": evaluate_metric_errors(
            y[test_indices], predictions, heads
        ),
        "baseline_state": evaluate_metric_errors(
            y[test_indices][base_in_test],
            predictions[base_in_test],
            heads,
        ),
        "selected_names": selected,
    }
    return result


def aggregate_fold_endpoint(folds, section):
    result = {}
    for suffix, label, unit in METRICS:
        absolute = np.asarray(
            [
                fold[section][suffix]["MAE"]
                for fold in folds
                if fold[section][suffix]["n"] > 0
            ]
        )
        result[suffix] = {
            "label": label,
            "unit": unit,
            "median_fold_MAE": float(np.median(absolute)),
            "mean_fold_MAE": float(absolute.mean()),
            "q25_fold_MAE": float(np.quantile(absolute, 0.25)),
            "q75_fold_MAE": float(np.quantile(absolute, 0.75)),
            "worst_fold_MAE": float(absolute.max()),
            "best_fold_MAE": float(absolute.min()),
        }
    return result


def surrogate_analysis():
    records, x, y, heads, cases, inputs = load_surrogate_data()
    baseline = baseline_mask(records, inputs)
    if baseline.sum() != len(APPROVED):
        raise RuntimeError("Expected one baseline material state for every approved case")

    lopo_folds = []
    for held_out in APPROVED:
        fold = lopo_fold(held_out, x, y, heads, cases, baseline)
        lopo_folds.append(fold)
        print(
            f"LOPO {held_out}: AF stress baseline MAE "
            f"{fold['baseline_state']['af_posterior_peak_vm_mpa']['MAE']:.4f} MPa",
            flush=True,
        )

    known_folds = []
    for fold_index in range(5):
        train_indices, validation_indices, test_indices = [], [], []
        for case_index, case in enumerate(APPROVED):
            indices = np.flatnonzero(cases == case).tolist()
            test_index = indices[fold_index % len(indices)]
            validation_index = indices[(fold_index + 1) % len(indices)]
            test_indices.append(test_index)
            validation_indices.append(validation_index)
            train_indices.extend(
                index
                for index in indices
                if index not in (test_index, validation_index)
            )
        train_indices = np.asarray(train_indices, dtype=int)
        validation_indices = np.asarray(validation_indices, dtype=int)
        test_indices = np.asarray(test_indices, dtype=int)
        selected, candidates = fit_select(
            x[train_indices],
            y[train_indices],
            x[validation_indices],
            y[validation_indices],
        )
        final_indices = np.r_[train_indices, validation_indices]
        final_models = {}
        for name in sorted(set(selected)):
            model = candidates[name]
            model.fit(x[final_indices], y[final_indices])
            final_models[name] = model
        predictions = np.column_stack(
            [
                final_models[name].predict(x[test_indices])[:, column]
                for column, name in enumerate(selected)
            ]
        )
        predictions = posterior_process(predictions, heads)
        known_folds.append(
            {
                "fold": fold_index + 1,
                "test_designs": int(test_indices.size),
                "selected_counts": dict(Counter(selected)),
                "errors": evaluate_metric_errors(y[test_indices], predictions, heads),
            }
        )
        print(
            f"Known geometry fold {fold_index + 1}: AF stress MAE "
            f"{known_folds[-1]['errors']['af_posterior_peak_vm_mpa']['MAE']:.4f} MPa",
            flush=True,
        )

    # Primary known-geometry calculation: all 13 baseline material states are
    # withheld together while every anatomy contributes other material states.
    train_indices, validation_indices, test_indices = [], [], []
    for case_index, case in enumerate(APPROVED):
        indices = np.flatnonzero(cases == case).tolist()
        baseline_index = next(index for index in indices if baseline[index])
        test_indices.append(baseline_index)
        validation_index = next(index for index in indices if index != baseline_index)
        validation_indices.append(validation_index)
        train_indices.extend(
            index
            for index in indices
            if index not in (baseline_index, validation_index)
        )
    train_indices = np.asarray(train_indices, dtype=int)
    validation_indices = np.asarray(validation_indices, dtype=int)
    test_indices = np.asarray(test_indices, dtype=int)
    selected, candidates = fit_select(
        x[train_indices],
        y[train_indices],
        x[validation_indices],
        y[validation_indices],
    )
    final_indices = np.r_[train_indices, validation_indices]
    final_models = {}
    for name in sorted(set(selected)):
        model = candidates[name]
        model.fit(x[final_indices], y[final_indices])
        final_models[name] = model
    known_prediction = np.column_stack(
        [
            final_models[name].predict(x[test_indices])[:, column]
            for column, name in enumerate(selected)
        ]
    )
    known_prediction = posterior_process(known_prediction, heads)
    validation_data = load_json(BASE / "validation_14.json")["cases"]
    patient_truth = np.asarray(
        [
            [float(validation_data[case]["own_ct"][head]) for head in heads]
            for case in APPROVED
        ]
    )
    parent_truth = y[test_indices]
    known_baseline = {
        "selected_counts": dict(Counter(selected)),
        "surrogate_vs_ct_reference": evaluate_metric_errors(
            patient_truth, known_prediction, heads
        ),
        "surrogate_vs_parent_fe": evaluate_metric_errors(
            parent_truth, known_prediction, heads
        ),
        "parent_fe_vs_ct_reference": evaluate_metric_errors(
            patient_truth, parent_truth, heads
        ),
    }

    start = time.perf_counter()
    # Use the first held-out model set for a timing-only query.
    timing_fold = lopo_folds[0]["held_out"]
    sample = x[np.flatnonzero(cases == timing_fold)[:1]]
    selected = lopo_folds[0]["selected_names"]
    # Refit once for an honest loaded-model timing target.
    outer = np.flatnonzero(cases != timing_fold)
    validation = []
    training = []
    for offset, case in enumerate([c for c in APPROVED if c != timing_fold]):
        indices = np.flatnonzero(cases == case).tolist()
        validation.append(indices[(offset + APPROVED.index(timing_fold)) % len(indices)])
        training.extend(index for index in indices if index != validation[-1])
    _, candidates = fit_select(x[training], y[training], x[validation], y[validation])
    loaded = {name: candidates[name] for name in set(selected)}
    times = []
    for _ in range(80):
        fold_start = time.perf_counter()
        unique_predictions = {
            name: model.predict(sample) for name, model in loaded.items()
        }
        predictions = np.column_stack(
            [
                unique_predictions[name][:, column]
                for column, name in enumerate(selected)
            ]
        )
        posterior_process(predictions, heads)
        times.append(time.perf_counter() - fold_start)

    result = {
        "approved_cases": APPROVED,
        "n_geometries": len(APPROVED),
        "n_designs": len(records),
        "n_features": int(x.shape[1]),
        "baseline_states": int(baseline.sum()),
        "lopo": {
            "fold_count": len(lopo_folds),
            "all_states": aggregate_fold_endpoint(lopo_folds, "all_states"),
            "baseline_state": aggregate_fold_endpoint(lopo_folds, "baseline_state"),
            "folds": lopo_folds,
        },
        "known_geometry_cv": {
            "fold_count": len(known_folds),
            "folds": known_folds,
            "baseline_holdout": known_baseline,
        },
        "inference_ms": float(np.median(times) * 1000.0),
    }
    write_json(R / "surrogate13_validation.json", result)
    return result


def main():
    R.mkdir(parents=True, exist_ok=True)
    cohort = cohort_analysis()
    paired = paired_analysis()
    dhi = dhi_associations()
    curved = curved_analysis()
    surrogate = surrogate_analysis()
    summary = {
        "source_case_set": 'external_data/study_audit.json',
        "approved_cases": APPROVED,
        "cohort": cohort,
        "paired": paired,
        "dhi": dhi,
        "curved": curved,
        "surrogate": {
            "n_designs": surrogate["n_designs"],
            "n_features": surrogate["n_features"],
            "lopo_baseline_state": surrogate["lopo"]["baseline_state"],
            "lopo_all_states": surrogate["lopo"]["all_states"],
            "inference_ms": surrogate["inference_ms"],
        },
    }
    write_json(R / "analysis_summary.json", summary)
    print(json.dumps(summary, indent=2, ensure_ascii=False)[:12000])


if __name__ == "__main__":
    main()
