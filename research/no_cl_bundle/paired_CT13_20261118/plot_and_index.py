"""Plot native paired differences by direction and level and index solver artifacts."""
import csv
import statistics

import report
import paired_study as study

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = study.STUDY


def agreement_plot(rows):
    fig, axes = plt.subplots(2, 4, figsize=(16, 7.6), sharex=True, sharey=True, layout="constrained")
    titles = ("Flexion", "Extension", "Left bending", "Right bending")
    for index, ((direction, _), title) in enumerate(zip(report.DIRECTIONS.items(), titles)):
        for level, segment in enumerate(study.DISCS):
            ax = axes[level, index]
            own = [r for r in rows if r["direction"] == direction and r["segment"] == segment
                   and r["both_native_verified"] == "True"]
            dx = [float(r["reference_minus_CT_deg"]) for r in own]
            ax.axhline(0, color="#9caeac", linewidth=.9)
            if len(dx) > 1:
                average = statistics.mean(dx)
                band = 1.96 * statistics.stdev(dx)
                ax.axhline(average, color="#285677", linewidth=1.05)
                for threshold in (average - band, average + band):
                    ax.axhline(threshold, linestyle="--", color="#285677", linewidth=.9, alpha=.7)
            for row, value in zip(own, dx):
                mean = (float(row["own_CT_ROM_deg"]) + float(row["reference_DHI_ROM_deg"])) / 2
                valid_geometry = row["both_loaded_mesh_and_bone_pass"] == "True"
                ax.scatter(mean, value, s=30, marker="o" if valid_geometry else "x",
                           color="#12796b" if valid_geometry else "#ba5845", zorder=2)
            ax.set_title(f"{title}  ·  {segment.replace('_', '–')}  (n={len(own)})", fontsize=11, loc="left")
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(alpha=.17)
    fig.suptitle("10 N·m · Paired range of motion", fontsize=18)
    fig.supxlabel("Mean ROM of the two models (°)   •   Green circles pass loaded mesh and bone checks   •   Red crosses are diagnostic")
    fig.supylabel("Reference + DHI minus own CT (°)")
    fig.savefig(ROOT / "ROM_agreement.png", dpi=160)
    plt.close(fig)


def field_index():
    selected = study.no_cl.read(ROOT / "cohort_preflight.json")["selected"]
    index = []
    filenames = {"rst": "result.rst", "displacement": "displacement.csv", "stress": "solid_s.txt",
                 "strain": "solid_e.txt", "reaction": "reaction.csv", "spring_forces": "spring_forces.csv",
                 "mapdl_log": "result.out", "apdl_workload": "solve.inp"}
    for patient in selected:
        for arm in study.ARMS:
            for direction in report.DIRECTIONS:
                case = ROOT / "cases" / patient / arm / "results" / ("rom_" + direction)
                verified = case / "verified_result.json"
                if not verified.exists():
                    continue
                fields = case / case.name
                locations = {role: (fields / filename).relative_to(ROOT).as_posix() if (fields / filename).is_file() else ""
                             for role, filename in filenames.items()}
                locations["native_verification"] = verified.relative_to(ROOT).as_posix()
                index.append(dict(patient=patient, arm=arm, direction=direction, **locations))
    report.csv_write("native_FE_file_index.csv", ("patient", "arm", "direction", *filenames, "native_verification"), index)


if __name__ == "__main__":
    with (ROOT / "paired_ROM.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    agreement_plot(rows)
    field_index()

