"""Build an Abaqus finite-strain, fiber-embedded L4-L5 disc check model."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np


R = Path(__file__).resolve().parent
BASE = R.parents[1]
sys.path.insert(0, str(BASE))
import parameterized as pb  # noqa: E402


LEVEL = "L4_L5"
EDGES = ((0, 1), (1, 2), (0, 2), (0, 3), (1, 3), (2, 3))
FIBER_ANGLE = math.radians(30.0)
FIBER_VOLUME_FRACTION = 0.16


def unit(vector):
    length = float(np.linalg.norm(vector))
    if length <= 1e-12:
        raise ValueError("Degenerate geometry")
    return vector / length


def material_parameters():
    return {
        3: {"name": "AF_MATRIX", "E": 2.292, "nu": 0.45, "kind": "neo"},
        4: {"name": "NP", "E": 0.764, "nu": 0.499, "kind": "neo"},
        5: {"name": "ENDPLATE", "E": 18.34, "nu": 0.40, "kind": "elastic"},
    }


def neo_parameters(E, nu):
    mu = E / (2.0 * (1.0 + nu))
    bulk = E / (3.0 * (1.0 - 2.0 * nu))
    return mu / 2.0, 2.0 / bulk


def write_node(stream, node_id, point):
    stream.write(
        f"{node_id}, {point[0]:.10g}, {point[1]:.10g}, {point[2]:.10g}\n"
    )


def build(case, motion="extension", mesh="quadratic"):
    source = json.loads((BASE / "validation_14.json").read_text(encoding="utf-8"))
    row = source["cases"][case]
    atlas = pb.study.geom.seed(pb.BUNDLE, 24)
    model = pb.make_model(row["landmarks"], atlas)
    carriers, reduced, compression = pb.fe.assembly(model, row["inputs"])
    state = reduced.solve(
        pb.fe.SOLVER_PARAMS,
        motion,
        moment_nm=7.5,
        force=500.0 * compression + 7500.0 * pb.fe.MOMENTS[motion],
    )
    if not state["mechanical_equilibrium_checks_passed"]:
        raise RuntimeError("Current reference solve failed before nonlinear export")
    q = np.asarray(state["q12"], dtype=float)

    component = next(c for c in model["components"] if c["name"] == LEVEL)
    low = component["node_offset"]
    high = low + component["node_count"]
    ids = np.flatnonzero(np.all((model["cells"] >= low) & (model["cells"] < high), axis=1))
    cells4 = np.asarray(model["cells"], dtype=int)[ids]
    cells10 = np.asarray(model["quadratic_cells"], dtype=int)[ids]
    connectivity = cells10 if mesh == "quadratic" else cells4
    nodes = np.unique(connectivity)
    inverse = np.full(len(model["points"]), -1, dtype=int)
    inverse[nodes] = np.arange(len(nodes))
    elements = inverse[connectivity] + 1
    points = np.asarray(model["points"], dtype=float)[nodes]
    vertex_points = np.asarray(model["points"], dtype=float)
    disc = next(d for d in model["anatomy"]["discs"] if d["name"] == LEVEL)
    center_xy = np.asarray(disc["center_xy"], dtype=float)
    roles = np.asarray(model["tissue_roles"], dtype=int)[ids]
    linear_carrier = carriers[1]
    _, linear_strain, _ = pb.fe.fields(linear_carrier, q)
    linear_principal = np.linalg.eigvalsh(linear_strain).max(axis=-1)
    centroids = vertex_points[model["cells"][ids]].mean(axis=1)
    disc_mid_y = 0.5 * (centroids[:, 1].min() + centroids[:, 1].max())
    disc_span_y = centroids[:, 1].max() - centroids[:, 1].min()
    posterior = centroids[:, 1] <= disc_mid_y - disc_span_y / 6.0

    af_vertices = cells4[roles == 3]
    af_ids = ids[roles == 3]

    fiber_lines = []
    for parent_id, vertices, host_id in zip(af_ids, af_vertices, np.flatnonzero(roles == 3)):
        xyz = vertex_points[vertices]
        centroid = xyz.mean(axis=0)
        radial = unit(np.r_[centroid[:2] - center_xy, 0.0])
        circumferential = np.array([-radial[1], radial[0], 0.0])
        vertical = np.array([0.0, 0.0, 1.0])
        directions = (
            math.cos(FIBER_ANGLE) * circumferential
            + math.sin(FIBER_ANGLE) * vertical,
            math.cos(FIBER_ANGLE) * circumferential
            - math.sin(FIBER_ANGLE) * vertical,
        )
        edges = []
        for first, second in EDGES:
            vector = xyz[second] - xyz[first]
            edges.append((unit(vector), first, second, float(np.linalg.norm(vector))))
        selected_indices = []
        for family, direction in enumerate(directions):
            ranked = sorted(
                (
                    (abs(float(edge[0] @ direction)), edge_index)
                    for edge_index, edge in enumerate(edges)
                    if edge_index not in selected_indices
                ),
                key=lambda item: item[0],
                reverse=True,
            )
            selected_indices.append(ranked[0][1])
        selected = [edges[index] for index in selected_indices]
        volume = abs(
            np.linalg.det(
                np.c_[np.ones(4), xyz]
            )
        ) / 6.0
        for family, (_, first, second, length) in enumerate(selected):
            area = FIBER_VOLUME_FRACTION * volume / (2.0 * max(length, 1e-8))
            fiber_lines.append(
                {
                    "host_id": int(host_id + 1),
                    "parent_id": int(parent_id + 1),
                    "family": family + 1,
                    "first": xyz[first],
                    "second": xyz[second],
                    "area_mm2": area,
                }
            )

    # Duplicate fiber-node coordinates so embedded elements have independent
    # constraint nodes rather than sharing solid-element degrees of freedom.
    next_node = len(nodes) + 1
    fiber_elements = []
    for item in fiber_lines:
        item["first_node"] = next_node
        item["second_node"] = next_node + 1
        next_node += 2
        fiber_elements.append(item)

    top_body = next(body for body in model["rigid_bodies"] if body["name"] == "L4")
    bottom_body = next(body for body in model["rigid_bodies"] if body["name"] == "L5")
    top_nodes = np.intersect1d(nodes, np.asarray(top_body["nodes"], dtype=int))
    bottom_nodes = np.intersect1d(nodes, np.asarray(bottom_body["nodes"], dtype=int))
    pilot_top = np.asarray(model["points"][top_body["pilot_node"]], dtype=float)
    translation = q[6:9]
    rotation = q[9:12]

    def skew(vector):
        x, y, z = vector
        return np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])

    omega = skew(rotation)
    top_displacement = (
        translation[None, :]
        + (points[inverse[top_nodes]] - pilot_top[None, :]) @ omega.T
    )

    output = R / "nonlinear" / (case if mesh == "quadratic" else case + "_coarse")
    output.mkdir(parents=True, exist_ok=True)
    deck = output / ("model.inp" if mesh == "quadratic" else "model_coarse.inp")
    with deck.open("w", encoding="ascii") as stream:
        stream.write("*HEADING\n")
        stream.write(
            f"Finite-strain fiber-embedded L4-L5 disc, {case}, {motion}; "
            "prescribed CT-reference endplate kinematics\n"
        )
        stream.write("*PREPRINT, ECHO=NO, MODEL=NO, HISTORY=NO\n")
        stream.write("*NODE, NSET=NALL\n")
        for index, point in enumerate(points, 1):
            write_node(stream, index, point)
        for item in fiber_elements:
            write_node(stream, item["first_node"], item["first"])
            write_node(stream, item["second_node"], item["second"])

    # Rewrite element definitions while retaining each parent element number.
    text = deck.read_text(encoding="ascii")
    element_number = 1
    element_sets = {}
    af_element_records = []
    element_types = (
        ("C3D10", "C3D10H", "C3D10")
        if mesh == "quadratic"
        else ("C3D4", "C3D4H", "C3D4")
    )
    for role, name, element_type in zip(
        (3, 4, 5), ("AF", "NP", "EP"), element_types
    ):
        chosen = np.flatnonzero(roles == role)
        selected_ids = []
        text += f"*ELEMENT, TYPE={element_type}, ELSET={name}\n"
        for index in chosen:
            text += (
                f"{element_number}, "
                + ", ".join(str(int(value)) for value in elements[index])
                + "\n"
            )
            selected_ids.append(element_number)
            if role == 3:
                af_element_records.append(
                    {
                        "abaqus_element": element_number,
                        "parent_element": int(ids[index] + 1),
                        "centroid_mm": centroids[index].tolist(),
                        "posterior": bool(posterior[index]),
                        "linear_max_principal_strain": float(
                            linear_principal[index].max() * 100.0
                        ),
                    }
                )
            element_number += 1
        element_sets[name] = selected_ids
    text += "*ELEMENT, TYPE=T3D2, ELSET=FIBERS\n"
    first_fiber_element = element_number
    for index, item in enumerate(fiber_elements, element_number):
        text += f"{index}, {item['first_node']}, {item['second_node']}\n"
        item["abaqus_element"] = index

    materials = material_parameters()
    for role, material in materials.items():
        text += f"*MATERIAL, NAME={material['name']}\n"
        if material["kind"] == "neo":
            c10, d1 = neo_parameters(material["E"], material["nu"])
            text += "*HYPERELASTIC, NEO HOOKE\n"
            text += f"{c10:.12g}, {d1:.12g}\n"
        else:
            text += "*ELASTIC\n"
            text += f"{material['E']:.12g}, {material['nu']:.12g}\n"
    text += "*MATERIAL, NAME=FIBER\n*ELASTIC\n450., 0.3\n"
    for role, name in ((3, "AF"), (4, "NP"), (5, "EP")):
        text += (
            f"*SOLID SECTION, ELSET={name}, MATERIAL={materials[role]['name']}\n"
        )
    mean_area = float(np.mean([item["area_mm2"] for item in fiber_elements]))
    text += f"*SOLID SECTION, ELSET=FIBERS, MATERIAL=FIBER\n{mean_area:.12g}\n"
    text += "*EMBEDDED ELEMENT, HOST ELSET=AF, ABSOLUTE EXTERIOR TOLERANCE=0.05\nFIBERS\n"

    top_set = [int(inverse[node] + 1) for node in top_nodes]
    bottom_set = [int(inverse[node] + 1) for node in bottom_nodes]
    text += "*NSET, NSET=BOTTOM\n" + ",".join(map(str, bottom_set)) + "\n"
    text += "*NSET, NSET=TOP\n" + ",".join(map(str, top_set)) + "\n"
    text += "*BOUNDARY\nBOTTOM, ENCASTRE\n"
    text += "*STEP, NAME=LOAD, NLGEOM=YES, INC=40\n"
    text += "*STATIC\n0.05, 1.0, 1e-6, 0.05\n"
    text += "*BOUNDARY\n"
    for node_index, displacement in zip(top_nodes, top_displacement):
        node_id = int(inverse[node_index] + 1)
        text += (
            f"{node_id}, 1, 1, {displacement[0]:.12g}\n"
            f"{node_id}, 2, 2, {displacement[1]:.12g}\n"
            f"{node_id}, 3, 3, {displacement[2]:.12g}\n"
        )
    text += "*OUTPUT, FIELD, VARIABLE=PRESELECT\n"
    text += "*ELEMENT OUTPUT, ELSET=AF, POSITION=INTEGRATION POINTS\n"
    text += "S, E\n"
    text += "*ELEMENT OUTPUT, ELSET=FIBERS, POSITION=INTEGRATION POINTS\n"
    text += "S, E\n"
    text += "*OUTPUT, HISTORY, FREQUENCY=1\n"
    text += "*END STEP\n"
    deck.write_text(text, encoding="ascii")

    total_af_volume = float(
        sum(
            abs(np.linalg.det(np.c_[np.ones((4, 1)), xyz])) / 6.0
            for xyz in vertex_points[af_vertices]
        )
    )
    total_fiber_volume = float(
        sum(
            item["area_mm2"]
            * np.linalg.norm(item["second"] - item["first"])
            for item in fiber_elements
        )
    )
    metadata = {
        "case": case,
        "motion": motion,
        "disc": LEVEL,
        "reference": "CT-reconstructed reference FE",
        "boundary_motion": "prescribed from the corresponding linear CT-reference solution",
        "q12": q.tolist(),
        "top_body_motion": {"translation_mm": translation.tolist(), "rotation_rad": rotation.tolist()},
        "finite_element": "Abaqus 2022, %s solids, NLGEOM=YES" % element_types[0],
        "mesh_order": mesh,
        "AF": "neo-Hookean matrix with embedded two-family tension-oriented truss reinforcement",
        "NP": "neo-Hookean near-incompressible solid",
        "endplate": "isotropic linear elastic",
        "fiber_angle_from_transverse_deg": 30.0,
        "nominal_fiber_volume_fraction": FIBER_VOLUME_FRACTION,
        "realized_fiber_volume_fraction": total_fiber_volume / total_af_volume,
        "fiber_section_area_mm2": mean_area,
        "solid_elements": int(len(elements)),
        "fiber_elements": int(len(fiber_elements)),
        "host_af_elements": int(np.count_nonzero(roles == 3)),
        "first_fiber_element": int(first_fiber_element),
        "linear_reference_peak": float(
            row["own_ct"][
                "L4_L5/study_extension/af_posterior_peak_principal_pct"
            ]
            if motion == "extension"
            else row["own_ct"][
                f"L4_L5/study_{motion}/af_posterior_peak_principal_pct"
            ]
        ),
        "af_element_map": af_element_records,
        "fiber_element_map": [
            {
                "abaqus_element": int(item["abaqus_element"]),
                "host_element": int(item["host_id"]),
                "parent_family": int(item["family"]),
                "area_mm2": float(item["area_mm2"]),
                "initial_length_mm": float(
                    np.linalg.norm(item["second"] - item["first"])
                ),
            }
            for item in fiber_elements
        ],
        "limitations": [
            "Isolated L4-L5 disc; adjacent segment and facet load sharing are not represented.",
            "Endplate displacement is prescribed from the CT-reference linear solution, so this checks constitutive response at matched kinematics rather than predicting ROM.",
            "Fiber trusses use elastic material; compression is inspected after solving and is not used to claim a tension-only implementation.",
        ],
        "deck": str(deck),
    }
    (output / "build.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(deck, "elements", len(elements), "fibers", len(fiber_elements), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", default="P11")
    parser.add_argument("--motion", default="extension")
    parser.add_argument("--mesh", choices=("quadratic", "corner"), default="quadratic")
    args = parser.parse_args()
    build(args.case, args.motion, args.mesh)


if __name__ == "__main__":
    main()
