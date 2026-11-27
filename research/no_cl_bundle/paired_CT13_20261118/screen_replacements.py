"""Evaluate replacement cases with the original 10 N m protocol and quality checks."""
import statistics
import sys

from report import DIRECTIONS, endpoint
import paired_study as study

ROOT = study.STUDY
REPLACEMENTS = ("P15", "P30", "P23", "P20", "P18", "P21", "P16", "P14", "P13")


def geometry_ready(patient, arm):
    path = ROOT / "cases" / patient / arm / "preflight.json"
    return path.is_file() and study.no_cl.read(path)["passed"]


def geometry_pass(result):
    return bool(result and result["native_verified"] and result["T10_pass"] is True
                and result["loaded_bone_pass"] is True)


def qualified(result):
    return geometry_pass(result) and result["requires_finite_motion_check"] is False


def screen_new_cases(patients):
    study.linear.CORES = 12
    study.condense.CORES = study.linear.CORES
    with study.FileLock(str(ROOT / "native.lock"), timeout=1800):
        for patient in patients:
            if not all(geometry_ready(patient, arm) for arm in study.ARMS):
                continue
            try:
                study.solve(patient, "dhi_reference")
                retained = [direction for direction in DIRECTIONS
                            if qualified(endpoint(patient, "dhi_reference", direction))]
                # A paired endpoint requires both arms to pass. Once the four
                # reference endpoints fail, an own-CT solve cannot yield a qualified pair.
                if retained:
                    study.solve(patient, "own_ct")
                print(f"{patient} reference directions passing all criteria: {retained}", flush=True)
            except Exception as exc:
                print(f"{patient}: {exc}", flush=True)


def summarize():
    original = study.no_cl.read(ROOT / "cohort_preflight.json")["selected"]
    cases = []
    for patient in (*original, *REPLACEMENTS):
        geometry = {arm: geometry_ready(patient, arm) for arm in study.ARMS}
        directions = []
        for direction, label in DIRECTIONS.items():
            own, ref = (endpoint(patient, arm, direction) for arm in study.ARMS)
            both = bool(own and ref)
            checks = {arm: None if result is None else {
                "numerical": result["native_verified"], "T10": result["T10_pass"],
                "loaded_bone": result["loaded_bone_pass"],
                "small_motion": result["requires_finite_motion_check"] is False,
                "qa_path": result["relative_postsolve_QA_path"],
            } for arm, result in zip(study.ARMS, (own, ref))}
            directions.append({
                "direction": direction, "label": label,
                "geometry_comparison_passed": geometry_pass(own) and geometry_pass(ref),
                "qualified": qualified(own) and qualified(ref),
                "arms": checks,
                "absolute_ROM_difference_deg": {
                    level: abs(ref["result"][level]["ROM_deg"] - own["result"][level]["ROM_deg"])
                    for level in study.DISCS
                } if both else None,
            })
        cases.append({"patient": patient, "cohort": "original" if patient in original else "replacement",
                      "neutral_geometry_passed": geometry,
                      "all_four_directions_qualified": all(item["qualified"] for item in directions),
                      "directions": directions})

    ready = [case["patient"] for case in cases if case["cohort"] == "replacement"
             and all(case["neutral_geometry_passed"].values())]
    reference_solved = sum(direction["arms"]["dhi_reference"] is not None
                           for case in cases for direction in case["directions"])
    reference_small_motion_pass = sum(check["small_motion"]
                                      for case in cases for direction in case["directions"]
                                      if (check := direction["arms"]["dhi_reference"]) is not None)
    strict_rows = sum(d["qualified"] for case in cases for d in case["directions"])
    whole = [case["patient"] for case in cases if case["all_four_directions_qualified"]]
    geometry_subset = [(case["patient"], d) for case in cases for d in case["directions"]
                       if d["geometry_comparison_passed"]]
    gaps = [gap for _, direction in geometry_subset
            for gap in direction["absolute_ROM_difference_deg"].values()]
    summary = {
        "original_cases": len(original),
        "replacement_cases_considered": list(REPLACEMENTS),
        "replacement_cases_passing_both_neutral_geometries": ready,
        "reference_directions_solved": reference_solved,
        "reference_directions_passing_small_motion": reference_small_motion_pass,
        "qualified_paired_patient_directions": strict_rows,
        "fully_qualified_patients": whole,
        "geometry_only_pairs": [{"patient": patient, "direction": d["direction"],
                                 "absolute_ROM_difference_deg": d["absolute_ROM_difference_deg"]}
                                for patient, d in geometry_subset],
        "geometry_only_ROM_MAE_deg": statistics.mean(gaps) if gaps else None,
        "geometry_only_ROM_max_abs_deg": max(gaps, default=None),
        "excluded_based_on_ROM_difference": False,
        "cases": cases,
    }
    out = ROOT / "replacement_screen.json"
    study.write(out, summary)
    print({key: value for key, value in summary.items() if key != "cases"})


if __name__ == "__main__":
    if len(sys.argv) > 1:
        screen_new_cases(sys.argv[1:])
    summarize()

