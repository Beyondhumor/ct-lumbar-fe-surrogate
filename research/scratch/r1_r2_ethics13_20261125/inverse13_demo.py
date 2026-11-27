"""Demonstrate surrogate-based modulus inversion on three approved cases."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from cohort13_analysis import (
    APPROVED,
    BASE,
    LEVELS,
    METRICS,
    R,
    baseline_mask,
    fit_select,
    load_json,
    load_surrogate_data,
    posterior_process,
    write_json,
)


DEMO_CASES = ("P11", "P22", "P19")
PARAMETERS = (
    ("L3_L4", "AF_E_mpa"),
    ("L4_L5", "AF_E_mpa"),
    ("L3_L4", "NP_E_mpa"),
    ("L4_L5", "NP_E_mpa"),
)


def encode(profile, values):
    vector = []
    for level in LEVELS:
        disc = profile["discs"][level]
        for key in ("center_xy_mm", "radii_xy_mm", "bottom_z_mm", "top_z_mm"):
            vector.extend(disc[key])
    for name in sorted(profile["facets"]):
        facet = profile["facets"][name]
        vector.extend(facet["center_mm"])
        vector.extend(facet["normal"])
        vector.extend((facet["area_mm2"], facet["gap_mm"]))
    vector.extend(profile["load_center_mm"])
    vector.extend(
        values[key]
        for key in ("AF_E34_mpa", "AF_E45_mpa", "NP_E34_mpa", "NP_E45_mpa")
    )
    return np.asarray(vector, dtype=float)


def model_for_held_out(case, x, y, heads, cases):
    training_cases = [item for item in APPROVED if item != case]
    training_indices, validation_indices = [], []
    for offset, item in enumerate(training_cases):
        indices = np.flatnonzero(cases == item).tolist()
        validation_index = indices[(offset + APPROVED.index(case)) % len(indices)]
        validation_indices.append(validation_index)
        training_indices.extend(index for index in indices if index != validation_index)
    training_indices = np.asarray(training_indices, dtype=int)
    validation_indices = np.asarray(validation_indices, dtype=int)
    selected, candidates = fit_select(
        x[training_indices],
        y[training_indices],
        x[validation_indices],
        y[validation_indices],
    )
    outer = np.flatnonzero(cases != case)
    models = {}
    for name in sorted(set(selected)):
        model = candidates[name]
        model.fit(x[outer], y[outer])
        models[name] = model
    return selected, models


def full_prediction(feature, selected, models, heads):
    unique_predictions = {
        name: model.predict(np.asarray([feature]))[0]
        for name, model in models.items()
    }
    prediction = np.asarray(
        [unique_predictions[name][column] for column, name in enumerate(selected)]
    )[None, :]
    return posterior_process(prediction, heads)[0]


def full_predictions(features, selected, models, heads):
    unique_predictions = {
        name: model.predict(features) for name, model in models.items()
    }
    prediction = np.column_stack(
        [unique_predictions[name][:, column] for column, name in enumerate(selected)]
    )
    return posterior_process(prediction, heads)


def target_columns(heads):
    columns = []
    keys = []
    for level in LEVELS:
        for suffix, _, _ in METRICS:
            keys.append(f"{level}/study_summary/{suffix}")
            columns.append(heads.index(keys[-1]))
    return keys, np.asarray(columns, dtype=int)


def material_values(base_inputs, scales):
    values = dict(base_inputs)
    for (level, key), scale in zip(PARAMETERS, scales):
        suffix = "34" if level == "L3_L4" else "45"
        field = f"{key[:-4]}{suffix}_mpa"
        if key.startswith("AF"):
            field = f"AF_E{suffix}_mpa"
        elif key.startswith("NP"):
            field = f"NP_E{suffix}_mpa"
        values[field] = float(base_inputs[field]) * float(scale)
    return values


def main():
    records, x, y, heads, cases, inputs = load_surrogate_data()
    baseline = baseline_mask(records, inputs)
    target_keys, target_idx = target_columns(heads)
    paired = {
        row["case"]: row
        for row in records
        if row["case"] in APPROVED
    }
    source_cases = load_json(BASE / "validation_14.json")["cases"]
    results = {}
    for case in DEMO_CASES:
        baseline_record = records[
            np.flatnonzero(baseline & (cases == case))[0]
        ]
        base_inputs = dict(baseline_record["inputs"])
        target = np.asarray(
            [float(paired[case]["outputs"][key]) for key in target_keys],
            dtype=float,
        )
        selected, models = model_for_held_out(case, x, y, heads, cases)
        scale = np.std(y[np.flatnonzero(cases != case)][:, target_idx], axis=0, ddof=1)
        scale = np.maximum(scale, np.maximum(np.abs(target) * 1e-6, 1e-9))

        def vector(scales):
            values = material_values(base_inputs, scales)
            feature = encode(source_cases[case]["landmarks"], values)
            return full_prediction(feature, selected, models, heads)

        def residual(scales):
            prediction = vector(scales)[target_idx]
            return (prediction - target) / scale

        starts = (
            np.ones(4),
            np.full(4, 0.86),
            np.full(4, 1.14),
        )
        solutions = []
        for start in starts:
            solution = least_squares(
                residual,
                start,
                bounds=(0.80, 1.20),
                xtol=1e-10,
                ftol=1e-10,
                gtol=1e-10,
                max_nfev=300,
            )
            solutions.append(solution)
        best = min(solutions, key=lambda item: np.linalg.norm(item.fun))
        values = material_values(base_inputs, best.x)
        prediction = vector(best.x)
        moduli = {
            level: {
                "AF_E_mpa": float(values[f"AF_E{suffix}_mpa"]),
                "NP_E_mpa": float(values[f"NP_E{suffix}_mpa"]),
            }
            for level, suffix in (("L3_L4", "34"), ("L4_L5", "45"))
        }
        input_payload = {
            "measurements": source_cases[case]["measurements"],
            "landmarks": source_cases[case]["landmarks"],
            "moduli": moduli,
            "inverse_demo": {
                "target": "CT-reconstructed reference model",
                "surrogate_training_patients": [item for item in APPROVED if item != case],
                "parameter_bounds": [0.80, 1.20],
            },
        }
        input_path = R / f"{case}_inverse_input.json"
        write_json(input_path, input_payload)
        results[case] = {
            "input": str(input_path),
            "baseline_moduli": {
                level: {
                    "AF_E_mpa": float(base_inputs[f"AF_E{suffix}_mpa"]),
                    "NP_E_mpa": float(base_inputs[f"NP_E{suffix}_mpa"]),
                }
                for level, suffix in (("L3_L4", "34"), ("L4_L5", "45"))
            },
            "estimated_moduli": moduli,
            "modulus_multipliers": {
                f"{level}/{key}": float(value)
                for (level, key), value in zip(PARAMETERS, best.x)
            },
            "surrogate_target_MAE": float(
                np.mean(np.abs(prediction[target_idx] - target))
            ),
            "surrogate_target_normalized_RMSE": float(
                np.sqrt(np.mean(((prediction[target_idx] - target) / scale) ** 2))
            ),
            "function_evaluations": int(best.nfev),
            "optimizer_status": int(best.status),
        }
        print(case, results[case]["modulus_multipliers"], results[case]["surrogate_target_normalized_RMSE"], flush=True)

    # A single-case posterior query benchmark demonstrates why batch inference
    # becomes qualitatively different from repeatedly calling the FE parent.
    case = DEMO_CASES[0]
    selected, models = model_for_held_out(case, x, y, heads, cases)
    baseline_record = records[np.flatnonzero(baseline & (cases == case))[0]]
    rng = np.random.default_rng(20261125)
    factors = rng.uniform(0.80, 1.20, size=(10000, 4))
    feature_matrix = np.asarray(
        [
            encode(
                source_cases[case]["landmarks"],
                material_values(baseline_record["inputs"], factor),
            )
            for factor in factors
        ]
    )
    start = time.perf_counter()
    sample_outputs = full_predictions(feature_matrix, selected, models, heads)[
        :, target_idx
    ]
    elapsed = time.perf_counter() - start
    benchmark = {
        "case": case,
        "samples": int(len(factors)),
        "outputs_per_sample": int(target_idx.size),
        "elapsed_s": float(elapsed),
        "queries_per_s": float(len(factors) / elapsed),
        "FE_only_estimated_hours_at_4_7_s_per_design": float(len(factors) * 4.7 / 3600),
    }
    summary = {
        "demo_cases": DEMO_CASES,
        "target_keys": target_keys,
        "cases": results,
        "posterior_benchmark": benchmark,
    }
    write_json(R / "inverse13_demo.json", summary)
    np.save(R / "inverse13_posterior_samples.npy", sample_outputs)
    print(json.dumps(benchmark, indent=2))


if __name__ == "__main__":
    main()
