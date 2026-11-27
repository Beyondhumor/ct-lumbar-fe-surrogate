"""DHI-inverse AF/NP modulus sensitivity, paired native FE endpoints."""
from pathlib import Path
import copy
import json
import pickle
import re
import shutil
import sys
import time
import traceback

# Import paired-field definitions first because modeling also defines report.py.
import compare_physical_metrics as metrics
study = metrics.study
np = study.np
ROOT = study.STUDY
OUT = ROOT / "DHI_modulus_inverse_20261119"
FROZEN = study.no_cl.read(study.PARAMETERS)
ORIGINAL_MAKE = study.native.make


def material_table(patient):
    measured = study.no_cl.read(ROOT / "cases" / patient / "input.json")["measurements"]
    result = {}
    for index, level in enumerate(study.DISCS):
        ratio = study.geom.dhi(measured[level]) / study.geom.dhi(study.geom.BASE_MEASURE[level])
        scale = FROZEN["disc_E_scale"][index]
        result[level] = {"DHI": study.geom.dhi(measured[level]),
                         "DHI_reference": study.geom.dhi(study.geom.BASE_MEASURE[level]),
                         "height_ratio": ratio, "AF_NP_modulus_multiplier": 1 / ratio,
                         "AF_E_mpa": 3 * scale / ratio, "NP_E_mpa": scale / ratio,
                         "EP_E_mpa": 24 * scale}
    return result


def native_make(out, params, active_ids):
    info = ORIGINAL_MAKE(out, params, active_ids)
    assignments = {}
    table = study.no_cl.read(out.parent.parent / "materials.json")
    for index, level in enumerate(study.DISCS):
        for role, tissue in ((3, "AF"), (4, "NP"), (5, "EP")):
            assignments[100 + 10 * index + role] = table[level][tissue + "_E_mpa"]
    path = out / "model.inp"
    text = path.read_text(encoding="ascii")
    for mid, young in assignments.items():
        pattern = rf"(?m)^MP,EX,{mid},[^\n]+$"
        text, matches = re.subn(pattern, f"MP,EX,{mid},{young:.16g}", text)
        study.require(matches == 2, f"Expected base and final role material {mid}, got {matches}")
    path.write_text(text, encoding="ascii")
    info["linear_model_sha256"] = study.digest(path)
    info["DHI_materials"] = table
    study.write(out / "manifest.json", info)
    return info


def prepare_base(patient, arm, dest, table, model):
    source = ROOT / "cases" / patient / arm / "linear_base"
    base = dest / "linear_base"
    if (base / "manifest.json").exists():
        return base, study.no_cl.read(base / "manifest.json")
    base.mkdir()
    for filename in ("points.npy", "model_preview.png"):
        shutil.copy2(source / filename, base / filename)
    info = study.no_cl.read(source / "manifest.json")
    text = (source / "model.inp").read_text(encoding="ascii") + "\n/PREP7\nALLSEL,ALL\n"
    for index, level in enumerate(study.DISCS):
        component = next(row for row in model["components"] if row["name"] == level)
        lo, hi = component["node_offset"], component["node_offset"] + component["node_count"]
        own = np.all((model["cells"] >= lo) & (model["cells"] < hi), axis=1)
        for role, tissue, poisson in ((3, "AF", .45), (4, "NP", .499), (5, "EP", .4)):
            mid = 100 + 10 * index + role
            text += f'MP,EX,{mid},{table[level][tissue + "_E_mpa"]:.16g}\nMP,PRXY,{mid},{poisson}\n'
            for eid in np.flatnonzero(own & (model["tissue_roles"] == role)) + 1:
                text += f"EMODIF,{eid},MAT,{mid}\n"
    text += "ALLSEL,ALL\nFINISH\n"
    (base / "model.inp").write_text(text, encoding="ascii")
    info.update(linear_model_sha256=study.digest(base / "model.inp"), DHI_materials=table,
                material_E_nu_unchanged=False)
    study.write(base / "manifest.json", info)
    return base, info


def solve_arm(patient, arm):
    dest = OUT / "cases" / patient / arm
    dest.mkdir(parents=True, exist_ok=True)
    completed = dest / "completed.json"
    if completed.exists():
        return
    table = material_table(patient)
    study.write(dest / "materials.json", table)
    old = ROOT / "cases" / patient / arm
    with (old / "research_model.pkl").open("rb") as stream:
        model = pickle.load(stream)
    shutil.copy2(old / "research_model.pkl", dest / "research_model.pkl")
    base, info = prepare_base(patient, arm, dest, table, model)
    for name in ("pure_extension", "pure_left"):
        if not (base / name / "result.json").is_file():
            study.wait_for_mapdl()
            study.retain_incomplete(base / name)
            study.linear.solve(base, name, info)
    condensed = dest / "condensed"
    if not (condensed / "verification.json").exists():
        study.wait_for_mapdl()
        study.retain_incomplete(condensed)
        study.require(study.condense.build(base, condensed, 240)["passed"], "New disc condensation failed")
    else:
        study.require(study.no_cl.read(condensed / "verification.json")["passed"], "Saved condensation failed")
    params = copy.deepcopy(FROZEN)
    params["disc_E_scale"] = [1., 1.]
    study.native.BASE, study.native.CONDENSED = base, condensed
    study.native.make = native_make
    reduced = study.reduced.ReducedModel(condensed)
    observations = {}
    for direction, _ in metrics.DIRECTIONS:
        result = dest / "results" / ("rom_" + direction)
        result.parent.mkdir(exist_ok=True)
        if not (result / "verified_result.json").is_file():
            record = reduced.solve(params, direction)
            study.require(record["mechanical_equilibrium_checks_passed"], "Reduced balance failed")
            study.wait_for_mapdl()
            study.retain_incomplete(result)
            study.native.verify(result, result.name, params, record, {
                "compression_n": 0, "moment_nmm": reduced.load(direction)[3:6].tolist()
            })
        # The field extractor uses the actual native stress and strain tensors.
        observations[direction] = metrics.measure(dest, model, direction)
    study.write(completed, {"patient": patient, "arm": arm, "materials": table,
                            "source_model_sha256": study.digest(old / "research_model.pkl"),
                            "observations": observations})
    print(patient, arm, "completed", flush=True)


def summarize(patients):
    rows = []
    for patient in patients:
        sources = {arm: OUT / "cases" / patient / arm / "completed.json" for arm in study.ARMS}
        if not all(path.is_file() for path in sources.values()):
            continue
        results = {arm: study.no_cl.read(path)["observations"] for arm, path in sources.items()}
        for direction, _ in metrics.DIRECTIONS:
            for level in study.DISCS:
                own, ref = (results[arm][direction][level] for arm in study.ARMS)
                values = {key: {"own_ct": own[key], "dhi_reference": ref[key],
                                "reference_minus_ct": ref[key] - own[key],
                                "absolute_difference": abs(ref[key] - own[key])}
                          for key, *_ in metrics.METRICS}
                rows.append({"patient": patient, "direction": direction, "level": level, "metrics": values})
    baseline = study.no_cl.read(ROOT / "physical_metrics_comparison.json")
    finished = sorted({r["patient"] for r in rows})
    originals = [r for r in baseline["rows"] if r["patient"] in finished]
    if rows:
        study.write(OUT / "comparison.json", {
            "patients": finished, "expected_patients": patients,
            "law": "AF/NP E = frozen per-segment E * DHI_reference / DHI_patient",
            "EP_DHI_dependent": False, "both_arms_same_moduli": True,
            "independent_material_validation": False,
            "baseline_statistics": metrics.summarize(originals),
            "trial_statistics": metrics.summarize(rows), "rows": rows,
            "materials": {patient: material_table(patient) for patient in finished}
        })


def main():
    OUT.mkdir(exist_ok=True)
    patients, _ = metrics.discover_patients()
    chosen = sys.argv[1:] or patients
    study.write(OUT / "design.json", {
        "law": "AF/NP E = E0 * (DHI_reference / DHI_patient)",
        "exponent": 1, "chosen_before_trial_outcomes": True,
        "baseline_parameters": FROZEN,
        "patients": patients,
        "DHI_reference_is_old_template_anchor": True,
        "interpretation": "Exploratory constitutive sensitivity. No clinical DHI-to-E law inferred.",
        "references": ["https://pubmed.ncbi.nlm.nih.gov/9167638/", "https://pubmed.ncbi.nlm.nih.gov/16371889/"]
    })
    study.linear.CORES = study.condense.CORES = 12
    failures = []
    with study.FileLock(str(ROOT / "native.lock"), timeout=1800):
        for patient in chosen:
            for arm in study.ARMS:
                try:
                    solve_arm(patient, arm)
                except Exception:
                    error = {"patient": patient, "arm": arm, "traceback": traceback.format_exc()}
                    failures.append(error)
                    print(error, flush=True)
            summarize(patients)
    study.write(OUT / "failures.json", failures)


if __name__ == "__main__":
    main()

