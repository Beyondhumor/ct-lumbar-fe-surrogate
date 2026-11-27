"""Paired own-CT vs case02 DHI model study using the frozen no-CL solver."""
import copy
import csv
import hashlib
import json
import os
from pathlib import Path
import pickle
import shutil
import sys
import time
import traceback

STUDY = Path(__file__).resolve().parent
BUNDLE = STUDY.parent
sys.path.insert(0, str(BUNDLE))
import no_cl

DLL_HANDLES = no_cl.prepare_runtime()
import analysis_engine as analysis
import dhi_preview
from filelock import FileLock
import geometry_model as geom
import geometry_review
import kinematics_guard
import linear_condense_build as condense
import linear_rom_native_verify as native
import linear_unilateral_reduced as reduced
import numpy as np
import psutil
import rom107_quadratic as quad
import strict_linear_trial as linear
import numerical_boundary_query as boundary_query
import rom106_research.facet_rebuild as facet_rebuild

_original_collision = facet_rebuild._direction_collision


def _screen_collision(surface, other, posterior_y, tolerance):
    try:
        return _original_collision(surface, other, posterior_y, tolerance)
    except ValueError as exc:
        if not str(exc).startswith("VTK posterior overlap candidates disagree"):
            raise
        return boundary_query._direction_collision(surface, other, posterior_y, tolerance)


facet_rebuild._direction_collision = _screen_collision

DISCS = ("L3_L4", "L4_L5")
ARMS = ("own_ct", "dhi_reference")
LEVELS = ("L3", "L4", "L5")
SOLVER_STUDIES = Path('external_data/studies')
PLANAR = SOLVER_STUDIES / "RealCT_ROM_20261023/planar"
COHORT = Path('external_data/cohort')
STUDY_CASES = STUDY / "cases"
PARAMETERS = BUNDLE / "historical/baselines/100/frozen_parameters.json"
SEEDS = (
    STUDY / "reconstructed/{patient}/source",
    PLANAR / "groups/{patient}/source",
    SOLVER_STUDIES / "NewCaseValidation_20261024/seed/{patient}/source",
    SOLVER_STUDIES / "CleanBoneValidation_20261024/seed/{patient}_clean/source",
    SOLVER_STUDIES / "ManualReferenceComparison_20261025/manual_reference_seeds/{patient}/source",
    SOLVER_STUDIES / "AdditionalTemplateValidation_20261025/reference_seeds/{patient}/source",
)


def write(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=True, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(test, detail):
    if not test:
        raise ValueError(detail)


def normalize(model, reference):
    prototypes = {link["name"]: link for link in reference["links"] if link["name"] not in no_cl.CAPSULAR_NAMES}
    found = {link["name"] for link in model["links"] if link["type"] == "CL" or "_CL_" in link["name"]}
    require(found == no_cl.CAPSULAR_NAMES, f"Unexpected CL names: {found}")
    model["links"] = [link for link in model["links"] if link["name"] not in found]
    require(len(model["links"]) == 18 and {link["name"] for link in model["links"]} == set(prototypes), "Unexpected ligament set")
    for link in model["links"]:
        prior = prototypes[link["name"]]
        require(link["type"] == prior["type"] and link["disc"] == prior["disc"], link["name"])
        for attribute in ("young_mpa", "area_mm2", "generalized_stiffness_n_per_mm", "solver_law", "tension_only"):
            link.pop(attribute, None)
            if attribute in prior:
                link[attribute] = prior[attribute]
    contacts = {c["name"]: c for c in reference["contacts"]}
    require(len(model["contacts"]) == 4 and {c["name"] for c in model["contacts"]} == set(contacts), "Unexpected facet set")
    for contact in model["contacts"]:
        prior = contacts[contact["name"]]
        for attr in ("normal_stiffness_mpa_per_mm", "foundation_thickness_mm"):
            contact[attr] = prior[attr]
    body_lookup = {body["name"]: body for body in model["rigid_bodies"]}
    model["rigid_bodies"] = [body_lookup[level] for level in LEVELS]
    require(model["fixed_rigid_bodies"] == ["L5"] and model["load_rigid_body"] == "L3", "Unexpected support or load")
    require(not model.get("follower_actuators") and not model.get("ties"), "Unexpected extra connection or preload")
    require(set(np.unique(model["materials"])) == {3, 4, 5}, "Unexpected disc tissue assignment")
    model = geom.calibrate_level(model, 1.)
    if "quadratic_cells" not in model:
        model = quad.elevate(model)
    model["geometry_report"]["capsular_ligament_removal"] = {
        "removed": sorted(found), "remaining_ligaments": 18, "remaining_soft_joints": 4
    }
    return model


def prepare_model(patient, arm, measurements, reference):
    dest = STUDY_CASES / patient / arm
    dest.mkdir(parents=True, exist_ok=True)
    audit_file = dest / "preflight.json"
    if audit_file.is_file():
        previous = no_cl.read(audit_file)
        replacement_seed = STUDY / "reconstructed" / patient / "source/research_model.pkl"
        revisit = not previous["passed"] and arm == "own_ct" and (
            previous.get("reason", "").startswith("VTK posterior overlap candidates disagree")
            or (replacement_seed.is_file() and previous.get("source") != str(replacement_seed.parent))
        )
        if not revisit:
            return previous
        snapshot = dest / "preflight_original.json"
        if not snapshot.is_file():
            shutil.copy2(audit_file, snapshot)
    geometry_root = BUNDLE
    evidence = {}
    try:
        if arm == "dhi_reference":
            model = geom.build(BUNDLE, measurements, theta=24, reference_L45_offset_mm=0.)
            evidence = {"source": "Bundled case02 no-CL reference; DHI relative to the same baseline as no_cl.py"}
        else:
            seed = next((Path(str(option).format(patient=patient)) for option in SEEDS
                         if (Path(str(option).format(patient=patient)) / "research_model.pkl").is_file()), None)
            require(seed is not None, "No archived CT-derived quadratically meshed candidate")
            source_model = seed / "research_model.pkl"
            with source_model.open("rb") as stream:
                model = pickle.load(stream)
            report = model["geometry_report"]
            require(report.get("patient_CT_case") == int(patient[1:]), "Patient seed has no matching CT case provenance")
            shifts = report.get("original_CT_bone_shifts_z_mm", {})
            require(set(shifts) == set(LEVELS) and all(abs(shifts[level]) < 1e-10 for level in LEVELS),
                    "Patient seed changed neutral pose or lacks bone pose provenance")
            geometry_root = dest / "ct_review"
            (geometry_root / "assets").mkdir(parents=True, exist_ok=True)
            for level in LEVELS:
                target = geometry_root / "assets" / (level + ".stl")
                shutil.copy2(seed / "geometry" / (level + ".stl"), target)
            evidence = {"source": str(seed), "seed_sha256": digest(source_model),
                        "bone_sha256": {level: digest(geometry_root / "assets" / (level + ".stl")) for level in LEVELS}}
        model = normalize(model, reference)
        geometry_qa = geometry_review.review(geometry_root, model)
        mesh_qa = quad.jacobian_check(model, np.zeros_like(model["points"]))
        audit = {"passed": bool(geometry_qa["passed"] and mesh_qa["passed"]),
                 "geometry": geometry_qa, "mesh": mesh_qa, "geometry_root": str(geometry_root), **evidence}
        if audit["passed"]:
            with (dest / "research_model.pkl").open("wb") as stream:
                pickle.dump(model, stream, protocol=5)
        write(audit_file, audit)
        return audit
    except Exception as exc:
        audit = {"passed": False, "reason": str(exc), "traceback": traceback.format_exc(), **evidence}
        write(audit_file, audit)
        return audit


def cohort_inputs():
    status = {}
    with (COHORT / "report/case_status.csv").open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            status[int(row["case_id"])] = row
    for path in sorted((PLANAR / "inputs").glob("P*.json")):
        entry = no_cl.read(path)
        case = entry["case_id"]
        if case == 2 or status[case]["linkage"] != "matched":
            continue
        yield path.stem, entry["measurements"], status[case]["interpolated_slices"].lower() == "true"


def preflight(only=None):
    reference = geom.seed(BUNDLE, 24)
    audits = []
    for patient, measurements, interpolated in cohort_inputs():
        if only and patient != only:
            continue
        dest = STUDY_CASES / patient
        dest.mkdir(parents=True, exist_ok=True)
        input_file = dest / "input.json"
        if not input_file.exists():
            write(input_file, {"measurements": measurements, "interpolated_CT_slices": interpolated})
        ratios = {d: geom.dhi(measurements[d]) / geom.dhi(geom.BASE_MEASURE[d]) for d in DISCS}
        results = {arm: prepare_model(patient, arm, measurements, reference)["passed"] for arm in ARMS}
        print(patient, results, flush=True)
        audits.append({"patient": patient, "interpolated_CT_slices": interpolated, "height_ratios": ratios, **results})
    if only is None:
        # Geometry eligibility is established blind to mechanical results.
        eligible = [row for row in audits if all(row[arm] for arm in ARMS)]
        eligible.sort(key=lambda row: (row["interpolated_CT_slices"], row["patient"]))
        write(STUDY / "cohort_preflight.json", {"target": 13, "preflight": audits,
              "selection_rule": "Eligible paired geometry only; original CT slices first, then ascending de-identified ID",
              "selected": [row["patient"] for row in eligible[:13]]})


def native_carrier(dest, model, audit):
    if not (dest / "geometry").is_dir():
        geometry_review.export_geometry(Path(audit["geometry_root"]), model, dest)
    if not (dest / "model_preview.png").is_file():
        dhi_preview.render(dest, model)
    if not (dest / "geometry_report.json").is_file():
        analysis.write(dest / "geometry_report.json", model["geometry_report"])
    if not (dest / "FE/model_manifest.json").is_file():
        protocol = analysis.protocol(BUNDLE, model, "validation", ["extension"])
        protocol["solve_neutral_equilibrium"] = False
        analysis.export(model, protocol, dest / "FE")


def clean_intermediate(folder):
    # The project runner discards generated MAPDL scratch while retaining RST and result tables.
    for name in ("result.full", "result.esav", "result.emat", "result.DSP", "result.db", "linear_model.db"):
        path = folder / name
        if path.is_file():
            path.unlink()


def wait_for_mapdl():
    deadline = time.monotonic() + 240
    while any((proc.info["name"] or "").lower() == "ansys241.exe"
              for proc in psutil.process_iter(["name"])):
        if time.monotonic() >= deadline:
            raise TimeoutError("Another MAPDL run is still active; left it running")
        time.sleep(1)


def retain_incomplete(path):
    if not path.exists():
        return
    require(path.resolve().is_relative_to(STUDY.resolve()), "Unexpected retry path")
    preserved = path.with_name(path.name + "_incomplete_" + str(time.time_ns()))
    require(preserved.parent.resolve().is_relative_to(STUDY.resolve()), "Unexpected retry location")
    path.rename(preserved)


def solve(patient, arm):
    dest = STUDY_CASES / patient / arm
    audit = no_cl.read(dest / "preflight.json")
    require(audit["passed"], f"{patient} {arm}: preflight failed")
    with (dest / "research_model.pkl").open("rb") as stream:
        model = pickle.load(stream)
    params = no_cl.read(PARAMETERS)
    status_path = dest / "solve_status.json"
    if status_path.is_file() and no_cl.read(status_path)["status"] == "completed":
        return
    status = {"status": "running", "results": {}, "frozen_parameter_sha256": digest(PARAMETERS)}
    write(status_path, status)
    try:
        native_carrier(dest, model, audit)
        base = dest / "linear_base"
        if (base / "manifest.json").is_file():
            info = no_cl.read(base / "manifest.json")
        else:
            info = linear.prepare(dest, base)
        require(len(info["links"]) == 18 and not any("_CL_" in link["name"] for link in info["links"]), "Unfiltered FE carrier")
        for name in ("pure_extension", "pure_left"):
            if not (base / name / "result.json").is_file():
                wait_for_mapdl()
                retain_incomplete(base / name)
                linear.solve(base, name, info)
            clean_intermediate(base / name)
        condensed = dest / "condensed"
        if (condensed / "verification.json").is_file():
            require(no_cl.read(condensed / "verification.json")["passed"], "Existing stiffness validation failure")
        else:
            wait_for_mapdl()
            retain_incomplete(condensed)
            require(condense.build(base, condensed, 240)["passed"], "Stiffness condensation validation failure")
        native.BASE = base
        native.CONDENSED = condensed
        reduced_model = reduced.ReducedModel(condensed)
        require(not any("_CL_" in row["name"] for row in reduced_model.rows), "Unexpected CL in condensed data")
        for direction in reduced.DIRECTIONS:
            name = "rom_" + direction
            case_root = dest / "results" / name
            case_root.parent.mkdir(exist_ok=True)
            verified_result = case_root / "verified_result.json"
            record = reduced_model.solve(params, direction)
            if verified_result.is_file():
                result = no_cl.read(verified_result)
            else:
                wait_for_mapdl()
                retain_incomplete(case_root)
                result = native.verify(case_root, name, params, record, {
                    "compression_n": 0, "moment_nmm": reduced_model.load(direction)[3:6].tolist()
                })
            field = case_root / name
            u = np.genfromtxt(field / "displacement.csv", delimiter=",", usecols=(0, 1, 2))[:len(model["points"])]
            qa_path = case_root / "postsolve_qa.json"
            if not qa_path.is_file():
                qa = {
                    "quadratic_mesh": quad.jacobian_check(model, u),
                    "kinematic_applicability": kinematics_guard.assess(model, u),
                }
                try:
                    qa["loaded_geometry"] = geometry_review.loaded_review(Path(audit["geometry_root"]), model, u)
                except Exception as exc:
                    qa["loaded_geometry"] = {"passed": False, "error": str(exc)}
                analysis.write(qa_path, qa)
            status["results"][direction] = result["ROM"]
            write(status_path, status)
            clean_intermediate(field)
        status["status"] = "completed"
        write(status_path, status)
    except Exception as exc:
        status.update(status="failed", reason=str(exc), traceback=traceback.format_exc())
        write(status_path, status)
        print(patient, arm, status["traceback"], flush=True)


def main():
    stage = sys.argv[1]
    if stage == "preflight":
        preflight(sys.argv[2] if len(sys.argv) == 3 else None)
        return
    require(stage == "solve", "Choose preflight or solve")
    patients = sys.argv[2:] or no_cl.read(STUDY / "cohort_preflight.json")["selected"]
    # A single MAPDL job uses the license at a time.
    linear.CORES = 12
    condense.CORES = linear.CORES
    with FileLock(str(STUDY / "native.lock"), timeout=1800):
        for patient in patients:
            for arm in ARMS:
                try:
                    solve(patient, arm)
                except Exception:
                    print(patient, arm, traceback.format_exc(), flush=True)


if __name__ == "__main__":
    main()

