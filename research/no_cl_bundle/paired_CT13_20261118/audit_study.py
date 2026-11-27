"""Verify measurement identity, scenario controls, and native file coverage."""
import csv
from pathlib import Path

import paired_study as study
import report

ROOT = study.STUDY


def main():
    cohort = study.no_cl.read(ROOT / "cohort_preflight.json")
    selected = cohort["selected"]
    assert len(selected) == len(set(selected)) == 13 and "P02" not in selected
    linkage = {r["case_id"]: r for r in study.no_cl.read(study.COHORT / "measurement_linkage.json")}
    exact_rows = set()
    cases = []
    for p in selected:
        src = study.no_cl.read(study.PLANAR / "inputs" / (p + ".json"))
        record = linkage[src["case_id"]]
        assert p == f'P{src["case_id"]:02d}' and record["status"] == "matched"
        assert record["matched_measurement_row"] == src["measurement_row"] and src["measurement_row"] not in exact_rows
        exact_rows.add(src["measurement_row"])
        expected = {disc: dict(zip(("a", "c", "n", "o"), record["measurements"][offset:offset+4]))
                    for disc, offset in zip(study.DISCS, (0, 5))}
        input_path = ROOT / "cases" / p / "input.json"
        assert expected == src["measurements"] == study.no_cl.read(input_path)["measurements"]
        case = {"patient": p, "measurement_input_sha256": study.digest(input_path),
                "interpolated_CT_slices": study.no_cl.read(input_path)["interpolated_CT_slices"],
                "new_bone_surface_reconstruction": (ROOT / "reconstructed" / p / "source/research_model.pkl").exists(),
                "arms": {}}
        for arm in study.ARMS:
            path = ROOT / "cases" / p / arm
            assert study.no_cl.read(path / "preflight.json")["passed"]
            arm_info = {"model_sha256": study.digest(path / "research_model.pkl")}
            solve_path = path / "solve_status.json"
            if solve_path.exists():
                status = study.no_cl.read(solve_path)
                assert status["frozen_parameter_sha256"] == study.digest(study.PARAMETERS)
                arm_info["status"] = status["status"]
                for d in status["results"]:
                    endpoint = path / "results" / ("rom_" + d)
                    recorded = study.no_cl.read(endpoint / "verified_result.json")
                    manifest = study.no_cl.read(endpoint / "manifest.json")
                    assert manifest["calibration_parameters"] == study.no_cl.read(study.PARAMETERS)
                    assert not any("_CL_" in item["name"] for item in manifest["links"])
                    assert recorded["ROM"] == status["results"][d]
                    execution = study.no_cl.read(endpoint / endpoint.name / "execution.json")
                    target = {"flexion": [-10000, 0, 0], "extension": [10000, 0, 0],
                              "left_bending": [0, -10000, 0], "right_bending": [0, 10000, 0]}
                    assert execution["compression_n"] == 0 and execution["moment_nmm"] == target[d]
                    assert execution["exit_code"] == 0 and not execution["native_errors"]
                    assert (endpoint / endpoint.name / "result.rst").stat().st_size > 0
                arm_info["verified_directions"] = sorted(status["results"])
            case["arms"][arm] = arm_info
        cases.append(case)
    study.write(ROOT / "study_audit.json", {
        "target_n": 13, "distinct_exact_linkage_rows": len(exact_rows),
        "selected": selected, "reference_case": "P02", "refit_performed": False,
        "protocol": {"CL_links": 0, "retained_ligaments": 18, "soft_joints": 4,
                     "moment_Nm": 10, "compression_N": 0, "fixed": "L5",
                     "primary_endpoint": "direction-specific segment ROM, deg",
                     "geometry_screen_mm": .075, "paired_agreement_margin": None},
        "frozen_parameter_sha256": study.digest(study.PARAMETERS), "cases": cases,
    })
    print(f"Verified {len(cases)} distinct input identities and all available MAPDL terminal states.")


if __name__ == "__main__":
    main()

