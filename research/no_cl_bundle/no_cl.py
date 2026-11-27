"""Build a no-CL geometry variant or replay the archived condensed ROM cases."""
import argparse
import json
import math
import os
from pathlib import Path
import pickle
import sys

ROOT = Path(__file__).resolve().parent
RUNTIME = Path(os.environ.get("SPINEDHI_RUNTIME", sys.prefix))
HIST = ROOT / "historical"
REFERENCE_CASES = {
    "090": HIST / "simple_rom_no_CL_height_20261105/height_090",
    "100": HIST / "simple_rom_no_CL_20261105",
    "110": HIST / "simple_rom_no_CL_height_20261105/height_110",
}
CAPSULAR_NAMES = {f"{disc}_CL_{side}" for disc in ("L3_L4", "L4_L5")
                  for side in ("L", "R")}


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write(path, value):
    with path.open("x", encoding="utf-8") as file:
        json.dump(value, file, ensure_ascii=False, indent=2, allow_nan=False)
        file.write("\n")


def prepare_runtime():
    temp = ROOT / "scratch"
    temp.mkdir(exist_ok=True)
    for name in ("TEMP", "TMP", "MPLCONFIGDIR"):
        os.environ[name] = str(temp)
    sys.path[:0] = [str(ROOT / name) for name in
                    ("modeling", "modeling/rom106_research", "engine")]
    paths = [RUNTIME, RUNTIME / "Library/bin", RUNTIME / "DLLs"]
    os.environ["PATH"] = os.pathsep.join([*(str(p) for p in paths), os.environ.get("PATH", "")])
    return [os.add_dll_directory(str(path)) for path in paths if path.is_dir()] if hasattr(os, "add_dll_directory") else []


def measurements_from_ratios(reference, ratios):
    measurements = {}
    for (disc, dimensions), ratio in zip(reference.items(), ratios):
        total = ratio * (dimensions["a"] + dimensions["c"])
        difference = dimensions["a"] - dimensions["c"]
        measurements[disc] = dict(dimensions, a=(total + difference) / 2,
                                  c=(total - difference) / 2)
    return measurements


def build(args):
    import geometry_model as geom
    from geometry_review import export_geometry, review
    from dhi_preview import render
    from rom107_quadratic import elevate

    if not args.name.isascii() or not args.name.replace("_", "").isalnum():
        raise ValueError("Use an ASCII alphanumeric run name with optional underscores.")
    dest = ROOT / "geometry_runs" / args.name
    if dest.exists():
        raise FileExistsError(dest)
    if args.input:
        supplied = read(args.input)
        measurements = supplied.get("measurements", supplied)
    else:
        measurements = measurements_from_ratios(geom.BASE_MEASURE, args.height_ratios)

    model = geom.build(ROOT, measurements, theta=24, reference_L45_offset_mm=0.0)
    removed = {link["name"] for link in model["links"]
               if link["type"] == "CL" or "_CL_" in link["name"]}
    if removed != CAPSULAR_NAMES:
        raise RuntimeError(f"Unexpected capsular connectors: {sorted(removed)}")
    model["links"] = [link for link in model["links"] if link["name"] not in removed]
    if len(model["links"]) != 18 or len(model["contacts"]) != 4:
        raise RuntimeError("Retained ligament or soft-joint count differs from the archived model.")
    model["geometry_report"]["capsular_ligament_removal"] = {
        "removed": sorted(removed), "remaining_ligaments": len(model["links"]),
        "remaining_soft_joints": len(model["contacts"])}
    geometry_review = review(ROOT, model)
    if not geometry_review["passed"]:
        raise ValueError(f"Geometry check failed: {geometry_review}")
    model = elevate(model)
    dest.mkdir(parents=True)
    with (dest / "no_cl_geometry.pkl").open("xb") as file:
        pickle.dump(model, file, protocol=5)
    export_geometry(ROOT, model, dest)
    render(dest, model)
    write(dest / "summary.json", {
        "removed_capsular_ligaments": sorted(removed),
        "remaining_ligaments": len(model["links"]), "soft_joint_surfaces": len(model["contacts"]),
        "tet10_count": len(model["quadratic_cells"]),
        "measurements_mm": measurements,
        "DHI_inputs": model["geometry_report"]["DHI_inputs"],
        "geometry_review": geometry_review,
        "ANSYS_executed": False, "mechanical_validation": None,
        "scope": "Reference-template geometry only. Archived 10 N·m ROM uses a separate native verification workflow."
    })
    print(dest)


def replay(args):
    from linear_unilateral_reduced import DIRECTIONS, ReducedModel

    rows = []
    for ratio, folder in REFERENCE_CASES.items():
        frozen = read(HIST / f"baselines/{ratio}/frozen_parameters.json")
        archived = read(folder / "state.json")
        if archived["parameters"] != frozen or archived["status"] != "completed":
            raise RuntimeError(f"Archived parameter or completion mismatch: {folder}")
        model = ReducedModel(folder / "condensed")
        if any(row.get("family") == "CL" or "_CL_" in row["name"] for row in model.rows):
            raise RuntimeError(f"A CL row was found in {folder}")
        for direction in DIRECTIONS:
            result = model.solve(frozen, direction, include_rows=False)
            saved = read(folder / f"rom_{direction}/reduced_solution.json")
            actual = result["q_physical_mm_rad"]
            expected = saved["q_physical_mm_rad"]
            error = max(abs(a - b) for a, b in zip(actual, expected))
            if (not math.isfinite(error) or error > 1e-9
                    or set(result["active_element_ids"]) != set(saved["active_element_ids"])):
                raise RuntimeError(f"Archived replay mismatch: {ratio}, {direction}")
            rows.append({"height_ratio": int(ratio)/100, "direction": direction,
                         "ROM_reduced_deg": result["ROM_deg"],
                         "saved_reduced_pose_max_difference": error})
    result = {"checked_cases": len(rows), "ANSYS_executed": False, "rows": rows}
    if args.save:
        write(ROOT / "offline_replay_verified.json", result)
    print(json.dumps(result, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    geometry = commands.add_parser("build")
    geometry.add_argument("--name", required=True)
    options = geometry.add_mutually_exclusive_group(required=True)
    options.add_argument("--height-ratios", nargs=2, type=float,
                         metavar=("L3_L4", "L4_L5"))
    options.add_argument("--input", type=Path, help="Per-disc a,c,n,o in mm.")
    replay_parser = commands.add_parser("replay")
    replay_parser.add_argument("--save", action="store_true")
    args = parser.parse_args()
    handles = prepare_runtime()
    if args.command == "build":
        build(args)
    else:
        replay(args)
    for handle in handles:
        handle.close()


if __name__ == "__main__":
    main()
