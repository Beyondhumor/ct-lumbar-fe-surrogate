"""Extract peak AF and fiber strains from an Abaqus nonlinear disc job."""

import argparse
import json
import os

import numpy as np
from odbAccess import openOdb


def principal_max(data):
    tensor = np.array(
        [
            [data[0], data[3], data[4]],
            [data[3], data[1], data[5]],
            [data[4], data[5], data[2]],
        ],
        dtype=float,
    )
    return float(np.linalg.eigvalsh(tensor).max())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", default="P11")
    parser.add_argument("--job", default="P11_nl2")
    args = parser.parse_args()
    case_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "nonlinear", args.case)
    with open(os.path.join(case_dir, "build.json"), "r") as stream:
        build = json.load(stream)
    mapping = {
        int(row["abaqus_element"]): row for row in build["af_element_map"]
    }
    fiber_mapping = {
        int(row["abaqus_element"]): row for row in build["fiber_element_map"]
    }
    odb = openOdb(os.path.join(case_dir, args.job + ".odb"))
    step = odb.steps[odb.steps.keys()[-1]]
    frame = step.frames[-1]
    instance = odb.rootAssembly.instances["PART-1-1"]

    strain = frame.fieldOutputs["LE"]
    af_values = strain.getSubset(region=instance.elementSets["AF"]).values
    posterior_values = []
    all_af_values = []
    for value in af_values:
        principal = principal_max(value.data)
        all_af_values.append(principal)
        if mapping[int(value.elementLabel)]["posterior"]:
            posterior_values.append(principal)
    fiber_values = strain.getSubset(region=instance.elementSets["FIBERS"]).values
    fiber_axial = [
        float(value.data[0]) for value in fiber_values if int(value.elementLabel) in fiber_mapping
    ]
    fiber_by_element = {}
    for value in fiber_values:
        element = int(value.elementLabel)
        if element not in fiber_mapping:
            continue
        fiber_by_element.setdefault(element, []).append(float(value.data[0]))
    odb.close()

    result = {
        "case": args.case,
        "motion": build["motion"],
        "linear_reference_posterior_AF_peak_strain_pct": build["linear_reference_peak"],
        "nonlinear_posterior_AF_peak_principal_strain_pct": float(
            np.max(posterior_values) * 100.0
        ),
        "nonlinear_all_AF_peak_principal_strain_pct": float(
            np.max(all_af_values) * 100.0
        ),
        "nonlinear_posterior_AF_p95_principal_strain_pct": float(
            np.quantile(np.asarray(posterior_values) * 100.0, 0.95)
        ),
        "fiber_axial_strain_pct": {
            "minimum": float(np.min(fiber_axial) * 100.0),
            "median": float(np.median(fiber_axial) * 100.0),
            "p95": float(np.quantile(fiber_axial, 0.95) * 100.0),
            "maximum": float(np.max(fiber_axial) * 100.0),
            "compressed_integration_points": int(np.count_nonzero(np.asarray(fiber_axial) < 0)),
            "total_integration_points": int(len(fiber_axial)),
        },
        "compressed_fiber_elements": sorted(
            element
            for element, values in fiber_by_element.items()
            if min(values) < 0.0
        ),
        "model": build,
        "interpretation_boundary": (
            "Finite-strain isolated-disc sensitivity at prescribed CT-reference endplate motion; "
            "not an experimental validation and not a replacement for full-spine ROM validation."
        ),
    }
    with open(os.path.join(case_dir, "nonlinear_result.json"), "w") as stream:
        stream.write(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2)[:5000])


if __name__ == "__main__":
    main()
