"""Landmark-driven L3–L5 template model using the existing no-CL FE solver."""

from copy import deepcopy
import argparse
import json
import os
from pathlib import Path
import pickle
import sys
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
BUNDLE = Path(os.environ.get("SPINEDHI_BUNDLE", str(HERE / "no_cl_bundle")))
SCRATCH = HERE / "scratch"
SCRATCH.mkdir(exist_ok=True)

# Use the archived FE implementation with per-run scratch files in this workspace.
sys.path.insert(0, str(BUNDLE / "surrogate_20261124"))
import generate as fe
import numpy as np
from dhi_geometry import POWERS, evaluate_surface
from measurement_prior import predict

study = fe.study
study.no_cl.ROOT = HERE
for key in ("TEMP", "TMP", "MPLCONFIGDIR"):
    os.environ[key] = str(SCRATCH)

DISC_LEVELS = ("L3_L4", "L4_L5")
LEVELS = ("L3", "L4", "L5")
RING = .75
STATIONS = np.array([[0., 0.], [-RING, 0.], [RING, 0.], [0., -RING], [0., RING]])


def finite(value, shape, name):
    array = np.asarray(value, dtype=float)
    if array.shape != shape or not np.isfinite(array).all():
        raise ValueError(f"{name} requires finite values with shape {shape}")
    return array


def pilot(model, level):
    return next(body["pilot_node"] for body in model["rigid_bodies"] if body["name"] == level)


def triangle_stats(points, faces):
    triangles = points[np.asarray(faces)]
    normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    areas = np.linalg.norm(normals, axis=1) / 2
    return np.average(triangles.mean(axis=1), axis=0, weights=areas), areas.sum(), normals


def facet_stats(points, contact):
    center, area, triangle_normals = triangle_stats(points, contact["slave_faces"])
    master = points[np.unique(contact["master_faces"])]
    master_center = master.mean(axis=0)
    normal = np.linalg.svd(master - master_center, full_matrices=False)[2][-1]
    if triangle_normals[0] @ normal < 0:
        normal *= -1
    return center, normal, float(area), float((master_center - center) @ normal)


def extract(model):
    """Benchmark annotation from neutral geometry, without loading any FE results."""
    origin = np.asarray(model["ras_origin_mm"]) + model["points"][pilot(model, "L5")]
    profile = {"version": 1, "discs": {}, "facets": {}}
    for disc in model["anatomy"]["discs"]:
        center, radii = np.asarray(disc["center_xy"]), np.asarray(disc["radii_xy"])
        stations = center + STATIONS * radii
        profile["discs"][disc["name"]] = {
            "center_xy_mm": (center - origin[:2]).tolist(),
            "radii_xy_mm": radii.tolist(),
            **{f"{side}_z_mm": (evaluate_surface(disc[f"{side}_surface"], stations) - origin[2]).tolist()
               for side in ("bottom", "top")},
        }
    points = model["points"] + model["ras_origin_mm"] - origin
    for contact in model["contacts"]:
        center, normal, area, gap = facet_stats(points, contact)
        profile["facets"][contact["name"]] = {
            "center_mm": center.tolist(), "normal": normal.tolist(), "area_mm2": area, "gap_mm": gap,
        }
    profile["load_center_mm"] = triangle_stats(points, model["load_faces"])[0].tolist()
    return profile


def surface(center, radii, samples):
    z, left, right, back, front = samples
    coefficients = np.zeros(len(POWERS))
    for power, value in [
        ((0, 0), z), ((1, 0), (right-left)/(2*RING)), ((0, 1), (front-back)/(2*RING)),
        ((2, 0), (right+left-2*z)/(2*RING**2)), ((0, 2), (front+back-2*z)/(2*RING**2)),
    ]:
        coefficients[POWERS.index(power)] = value
    return {"basis": "polynomial", "center_xy": center.tolist(),
            "radii_xy": radii.tolist(), "coefficients": coefficients.tolist()}


def update_disc(disc, record, origin):
    center = finite(record["center_xy_mm"], (2,), "disc center") + origin[:2]
    radii = finite(record["radii_xy_mm"], (2,), "disc radii")
    if (radii <= 0).any():
        raise ValueError("Disc radii must be positive")
    # Remove template-specific contours/diagnostics for the replaced disc geometry.
    updated = {key: disc[key] for key in
               ("name", "upper", "lower", "endplate_thickness_mm", "nucleus_radius_fraction")}
    updated.update(center_xy=center.tolist(), radii_xy=radii.tolist(),
                   geometry_method="ellipse and five vertical landmarks per endplate")
    for side in ("bottom", "top"):
        z = finite(record[f"{side}_z_mm"], (5,), side) + origin[2]
        field = surface(center, radii, z)
        slopes = np.array([field["coefficients"][POWERS.index(k)] for k in [(1, 0), (0, 1)]]) / radii
        updated[f"{side}_surface"] = field
        updated[f"{side}_plane"] = [*slopes.tolist(), float(z[0] - slopes @ center)]
    return updated


def transform_face(points, old, new, side):
    """Map one vertebral endplate's local frame to the new disc geometry."""
    old_center, new_center = np.asarray(old["center_xy"]), np.asarray(new["center_xy"])
    uv = (points[:, :2] - old_center) / np.asarray(old["radii_xy"])
    xy = new_center + uv * np.asarray(new["radii_xy"])
    # Continue the center slope outside the disc with a bounded curvature correction.
    # This avoids extrapolating a fitted bowl across the posterior elements.
    bounded = uv / np.maximum(1., np.linalg.norm(uv, axis=1))[:, None]
    def height(disc):
        field = disc[f"{side}_surface"]
        center, radius = np.asarray(disc["center_xy"]), np.asarray(disc["radii_xy"])
        z = evaluate_surface(field, center + bounded * radius)
        plane = np.asarray(disc[f"{side}_plane"])
        return z + ((uv - bounded) * radius) @ plane[:2]
    return np.c_[xy, points[:, 2] + height(new) - height(old)]


def transport_bone(points, level, baseline, target):
    connected = [(i, side) for i, disc in enumerate(baseline) for side, host in
                 (("top", disc["upper"]), ("bottom", disc["lower"])) if host == level]
    transforms = [transform_face(points, baseline[i], target[i], side) for i, side in connected]
    if len(transforms) == 1:
        return transforms[0]
    top, bottom = [evaluate_surface(baseline[i][side + "_surface"],
                                    np.asarray(baseline[i]["center_xy"])[None])[0]
                   for i, side in connected]
    weight = np.clip((points[:, 2] - bottom) / (top - bottom), 0., 1.)[:, None]
    return weight * transforms[0] + (1. - weight) * transforms[1]


def move_facet(points, reference, contact, record, origin):
    center, normal, area, _ = facet_stats(reference, contact)
    desired = finite(record["normal"], (3,), "facet normal")
    length = np.linalg.norm(desired)
    target_area, target_gap = float(record["area_mm2"]), float(record["gap_mm"])
    if length < 1e-8 or not np.isfinite([target_area, target_gap]).all() or min(target_area, target_gap) <= 0:
        raise ValueError("Facet area, gap and normal magnitude must be positive")
    desired /= length
    new_center = finite(record["center_mm"], (3,), "facet center") + origin
    from scipy.spatial.transform import Rotation
    axis = np.cross(normal, desired)
    sine = np.linalg.norm(axis)
    cosine = np.clip(normal @ desired, -1., 1.)
    if sine < 1e-12:
        if cosine < 0:
            helper = np.eye(3)[np.argmin(np.abs(normal))]
            axis = np.cross(normal, helper)
            rotation = Rotation.from_rotvec(np.pi * axis / np.linalg.norm(axis))
        else:
            rotation = Rotation.identity()
    else:
        rotation = Rotation.from_rotvec(np.arctan2(sine, cosine) * axis / sine)
    for sides, offset in (("slave_faces", 0.), ("master_faces", target_gap)):
        nodes = np.unique(contact[sides])
        local = reference[nodes] - center
        local -= (local @ normal)[:, None] * normal
        points[nodes] = new_center + rotation.apply(local * np.sqrt(target_area / area)) + offset * desired


def make_model(profile, template=None, *, facets=True, load_center=True):
    """Create a new T10 model from numerical landmarks and the fixed atlas."""
    if profile["version"] != 1 or set(profile["discs"]) != set(DISC_LEVELS):
        raise ValueError("Expected version 1 landmarks for both L3_L4 and L4_L5")
    template = study.geom.seed(BUNDLE, 24) if template is None else template
    atlas = deepcopy(template)
    origin = np.asarray(template["ras_origin_mm"])
    pivot = origin + template["points"][pilot(template, "L5")]
    reference = template["points"] + origin
    world = reference.copy()
    baseline = template["anatomy"]["discs"]
    updated = [update_disc(d, profile["discs"][d["name"]], pivot) for d in baseline]
    for body in atlas["rigid_bodies"]:
        ids = np.unique(np.r_[body["pilot_node"], body["nodes"]])
        world[ids] = transport_bone(reference[ids], body["name"], baseline, updated)
    if facets:
        names = {contact["name"] for contact in atlas["contacts"]}
        if set(profile["facets"]) != names:
            raise ValueError("Expected left/right facet measurements at both levels")
        for contact in atlas["contacts"]:
            move_facet(world, reference, contact, profile["facets"][contact["name"]], pivot)
    if load_center:
        center = triangle_stats(world, atlas["load_faces"])[0]
        delta = finite(profile["load_center_mm"], (3,), "load center") + pivot - center
        world[np.unique(atlas["load_faces"])] += delta
    atlas["points"] = world - origin
    atlas["anatomy"]["discs"] = updated
    for level, vertebra in atlas["anatomy"]["vertebrae"].items():
        if "centroid" in vertebra:
            centroid = np.asarray(vertebra["centroid"])[None]
            vertebra["centroid"] = transport_bone(centroid, level, baseline, updated)[0].tolist()
    for disc in updated:
        atlas["anatomy"]["vertebrae"][disc["upper"]]["inferior_plane"] = disc["top_plane"]
        atlas["anatomy"]["vertebrae"][disc["lower"]]["superior_plane"] = disc["bottom_plane"]
    atlas["geometry_report"] = {"geometry": {}, "landmarks": deepcopy(profile),
                                "atlas": "fixed P02 no-CL geometry seed",
                                "facet_landmarks_applied": facets, "load_center_applied": load_center}
    atlas = study.geom.remesh(atlas, 24)
    return study.normalize(atlas, template)


def material_values(measurements, moduli=None):
    """Inverse DHI defaults with independent AF and NP overrides in MPa."""
    values = {}
    if set(measurements) != set(DISC_LEVELS):
        raise ValueError("Expected a, c, n, o measurements for both discs")
    if moduli is not None and set(moduli) != set(DISC_LEVELS):
        raise ValueError("Expected moduli for both discs")
    for i, (suffix, level) in enumerate(zip(("34", "45"), DISC_LEVELS)):
        ratio = study.geom.dhi(measurements[level]) / study.geom.dhi(study.geom.BASE_MEASURE[level])
        scale = fe.FROZEN["disc_E_scale"][i] / ratio
        values["DHI_ratio" + suffix] = ratio
        for tissue, default in (("AF", 3*scale), ("NP", scale)):
            key = f"{tissue}_E_mpa"
            value = float(moduli[level][key]) if moduli is not None else default
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"{level}/{key} must be positive and finite")
            values[f"{tissue}_E{suffix}_mpa"] = value
    return values


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="DHI measurement JSON, optionally with anatomical landmarks")
    parser.add_argument("--annotate-from", type=Path, help="Optional neutral landmarks from an existing trusted CT model")
    parser.add_argument("--preview", action="store_true", help="Write a rotatable preview of the FE components")
    parser.add_argument("--output", type=Path, required=True, help="New result directory")
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(output)
    inputs = load_json(args.input)
    measurements = inputs["measurements"]
    values = material_values(measurements, inputs.get("moduli"))
    geometry_source = "supplied_landmarks"
    profile = inputs.get("landmarks")
    if args.annotate_from:
        if profile is not None:
            parser.error("Anatomical landmarks are already present in the input JSON.")
        with args.annotate_from.open("rb") as stream:
            profile = extract(pickle.load(stream))
        geometry_source = "landmarks_from_archived_ct_geometry"
    if profile is None:
        profile = predict(measurements, load_json(HERE / "measurement_geometry_prior.json"))
        geometry_source = "geometry_inferred_from_a_c_n_o"
    model = make_model(profile)
    audit = study.quad.jacobian_check(model, np.zeros_like(model["points"]))
    if not audit["passed"]:
        raise ValueError("Generated T10 geometry failed the reference mesh audit")
    result = fe.fe(values, model)
    model["analysis_inputs"] = values
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="landmark_fe_", dir=output.parent) as folder:
        staging = Path(folder) / "result"
        staging.mkdir()
        with (staging / "research_model.pkl").open("xb") as stream:
            pickle.dump(model, stream, protocol=5)
        fe.write(staging / "model_input.json", {**inputs, "landmarks": profile})
        fe.write(staging / "result.json", {"input_geometry_source": geometry_source, "inputs": values,
                                         "loads": fe.LOADS, "mesh": audit, "outputs": result})
        if args.preview:
            from landmark_fe_preview import render
            render(model, staging / "model_preview.html", BUNDLE / "modeling" / "vendor")
        staging.rename(output)
    print(output)


if __name__ == "__main__":
    main()
