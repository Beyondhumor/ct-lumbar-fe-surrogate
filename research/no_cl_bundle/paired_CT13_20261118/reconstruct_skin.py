"""Reconstruct rigid-bone skins from their own CT labels with no rigid pose change."""
import copy
from pathlib import Path
import pickle
import shutil
import sys
import traceback
from types import ModuleType

import paired_study as study
from adjacent_selfcheck import validate_adjacent
import nibabel as nib
import numpy as np
import pyvista as pv
from scipy import ndimage
from skimage.measure import marching_cubes
import trimesh
from vtkmodules.vtkCommonDataModel import vtkTriangle

STUDY = study.STUDY
LEVELS = study.LEVELS


def raw_bones(labels):
    image = nib.load(labels)
    volume = np.asanyarray(image.dataobj)
    bones = {}
    for level, label in zip(LEVELS, (29, 28, 27)):
        mask = volume == label
        found = np.where(mask)
        lo = np.array([coords.min() for coords in found])
        hi = np.array([coords.max() for coords in found]) + 1
        cropped = mask[tuple(slice(a, b) for a, b in zip(lo, hi))]
        components, _ = ndimage.label(cropped)
        counts = np.bincount(components.ravel())
        counts[0] = 0
        study.require(counts.max() >= 0.999 * cropped.sum(), f"{level}: disconnected segmentation")
        points, faces, _, _ = marching_cubes(np.pad(components == counts.argmax(), 2), 0.5, allow_degenerate=False)
        surface = trimesh.Trimesh(nib.affines.apply_affine(image.affine, points + lo - 2), faces, process=True)
        surface.fix_normals()
        study.require(surface.is_volume and surface.body_count == 1, f"{level}: raw extraction isn't one closed bone")
        bones[level] = surface
    return bones


def rings(faces, vertices):
    selected = np.zeros_like(vertices)
    selected[np.unique(faces[np.any(vertices[faces], axis=1)])] = True
    return selected


def suggested_smoothing(bones):
    interface = {level: np.zeros(len(bones[level].vertices), dtype=bool) for level in LEVELS}
    keys = {level: np.ascontiguousarray(bones[level].vertices.round(7)).view("V24").ravel() for level in LEVELS}
    for upper, lower in zip(LEVELS, LEVELS[1:]):
        _, up, down = np.intersect1d(keys[upper], keys[lower], return_indices=True)
        interface[upper][up] = True
        interface[lower][down] = True
    points = {}
    for level, surface in bones.items():
        faces = surface.faces
        locked = rings(faces, interface[level])
        transition = rings(faces, locked) & ~locked
        weights = np.ones(len(surface.vertices))
        weights[locked] = 0
        weights[transition] = 0.5
        coordinates = surface.vertices.copy()
        cells = np.c_[np.full(len(faces), 3), faces].ravel()
        for steps in (40, 20):
            smoothed = pv.PolyData(coordinates, cells).smooth_taubin(n_iter=steps, pass_band=.02, normalize_coordinates=True)
            study.require(np.array_equal(smoothed.faces.reshape(-1, 4)[:, 1:], faces), f"{level}: smoothing changes topology")
            coordinates += weights[:, None] * (smoothed.points - coordinates)
        study.require(np.array_equal(coordinates[locked], surface.vertices[locked]), f"{level}: protected interface moved")
        points[level] = coordinates
    return points


def self_intersection(surface):
    triangles = surface.triangles
    faces = surface.faces
    bounds = np.c_[triangles.min(axis=1), triangles.max(axis=1)]
    tree = trimesh.util.bounds_tree(bounds)
    for index, box in enumerate(bounds):
        nearby = np.array([other for other in tree.intersection(box) if other > index], dtype=int)
        nearby = nearby[~np.any(np.isin(faces[nearby], faces[index]), axis=1)]
        for other in nearby:
            if vtkTriangle.TrianglesIntersect(*triangles[index], *triangles[other]):
                return [index, int(other)]
    return None


def audit_surfaces(raw, proposed, alpha, trial):
    assets = trial / "assets"
    assets.mkdir(parents=True, exist_ok=True)
    stats = {}
    for level, template in raw.items():
        surface = template.copy()
        surface.vertices = template.vertices + alpha * (proposed[level] - template.vertices)
        target = assets / (level + ".stl")
        surface.export(target)
        recovered = trimesh.load(target, force="mesh")
        deviation = float(np.linalg.norm(surface.vertices - template.vertices, axis=1).max())
        volume_drift = float(surface.volume / template.volume - 1)
        original_normals = np.cross(template.triangles[:, 1] - template.triangles[:, 0], template.triangles[:, 2] - template.triangles[:, 0])
        new_normals = np.cross(surface.triangles[:, 1] - surface.triangles[:, 0], surface.triangles[:, 2] - surface.triangles[:, 0])
        normals_preserved = bool(np.all(np.einsum("ij,ij->i", original_normals, new_normals) > 0))
        stats[level] = {"max_vertex_displacement_mm": deviation, "relative_volume_change": volume_drift,
                        "triangle_normals_preserved": normals_preserved, "sha256": study.digest(target)}
        valid = recovered.is_volume and recovered.body_count == 1 and np.min(recovered.area_faces) > 1e-10
        if not (valid and normals_preserved and deviation < 2 and abs(volume_drift) < .05):
            return stats, False
        witness = self_intersection(recovered)
        stats[level]["nonadjacent_intersection"] = witness
        stats[level]["adjacent_check"] = validate_adjacent(recovered)
        if witness is not None or not stats[level]["adjacent_check"]["passed"]:
            return stats, False
    return stats, True


def archived_seed(entry, work):
    patient = entry["group_id"]
    for option in study.SEEDS[1:]:
        seed = Path(str(option).format(patient=patient)) / "research_model.pkl"
        if seed.is_file():
            with seed.open("rb") as stream:
                return pickle.load(stream), str(seed)
    # Reuse the patient-specific soft-tissue reconstruction from its own mesh and landmarks.
    # The historical script only calls these five helpers during build().
    helper = ModuleType("run200")
    helper.ROOT = study.BUNDLE
    helper.geom = study.geom
    helper.analysis = study.analysis
    helper.require = study.require
    helper.read = study.no_cl.read
    helper.write = study.analysis.write
    helper.sha = study.digest
    sys.modules[helper.__name__] = helper
    sys.path.append(str(STUDY))
    import unified_patient_seed
    soft_tissue_geometry = work / "soft_tissue_geometry"
    soft_tissue_geometry.mkdir(exist_ok=True)
    return unified_patient_seed.build(entry, soft_tissue_geometry), str(entry["source_mesh"])


def reconstruct(patient):
    work = STUDY / "reconstructed" / patient
    work.mkdir(exist_ok=True, parents=True)
    receipt = work / "reconstruction.json"
    if receipt.exists():
        previous = study.no_cl.read(receipt)
        repaired_export_path_error = ("[Errno 2]" in previous.get("reason", "")
                                      and "reference_planar_disc_anatomy.json" in previous.get("reason", ""))
        if not repaired_export_path_error:
            return
        original_receipt = work / "reconstruction_before_export_retry.json"
        if not original_receipt.is_file():
            shutil.copy2(receipt, original_receipt)
    entry = study.no_cl.read(study.PLANAR / "inputs" / (patient + ".json"))
    labels = study.COHORT / "cases" / ("case" + patient[1:]) / "images/segmentation.nii.gz"
    record = {"patient": patient, "segmentation_sha256": study.digest(labels), "trials": [],
              "bone_pose_changed": False, "selection_uses_ROM": False, "passed": False}
    try:
        model, source = archived_seed(entry, work)
        record["soft_tissue_source"] = source
        study.require(model["geometry_report"]["patient_CT_case"] == entry["case_id"], "Mismatched model source")
        raw = raw_bones(labels)
        proposal = suggested_smoothing(raw)
        for alpha in (.5, .25, .125, 0.):
            trial = work / str(alpha)
            trial.mkdir(exist_ok=True)
            try:
                checks, closed = audit_surfaces(raw, proposal, alpha, trial)
                geometry = study.geometry_review.review(trial, model) if closed else None
                record["trials"].append({"alpha": alpha, "bone_checks": checks, "geometry": geometry})
                if geometry and geometry["passed"]:
                    dest = work / "source"
                    (dest / "geometry").mkdir(parents=True, exist_ok=True)
                    output = copy.deepcopy(model)
                    origin = np.asarray(output["ras_origin_mm"])
                    host = {int(n): body["name"] for body in output["rigid_bodies"] for n in body["nodes"]}
                    bones = {}
                    for level in LEVELS:
                        bone = trial / "assets" / (level + ".stl")
                        shutil.copy2(bone, dest / "geometry" / (level + ".stl"))
                        bones[level] = trimesh.load(bone, force="mesh")
                    distances = {}
                    for link in output["links"]:
                        if link["type"] == "CL":
                            continue
                        ds = []
                        for node in link["nodes"]:
                            point = output["points"][node] + origin
                            projected, distance, _ = trimesh.proximity.closest_point(bones[host[node]], point[None, :])
                            output["points"][node] = projected[0] - origin
                            ds.append(float(distance[0]))
                        distances[link["name"]] = ds
                    record.update(passed=True, alpha=alpha, projected_ligament_anchor_distances_mm=distances)
                    output["geometry_report"]["same_patient_label_reconstruction"] = {
                        "source": str(receipt), "alpha": alpha, "bone_pose_changed": False
                    }
                    with (dest / "research_model.pkl").open("wb") as stream:
                        pickle.dump(output, stream, protocol=5)
                    break
            except Exception as exc:
                record["trials"].append({"alpha": alpha, "reason": str(exc)})
    except Exception as exc:
        record.update(reason=str(exc), traceback=traceback.format_exc())
    study.analysis.write(receipt, record)
    print(patient, "reconstruction passed" if record["passed"] else "reconstruction rejected",
          record.get("reason", ""), flush=True)


if __name__ == "__main__":
    for candidate in sys.argv[1:]:
        reconstruct(candidate)

