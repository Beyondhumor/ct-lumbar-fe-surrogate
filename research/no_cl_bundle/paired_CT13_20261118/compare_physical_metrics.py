"""Compare non-ROM metrics from archived paired CT and DHI MAPDL solutions."""
from concurrent.futures import ProcessPoolExecutor
import math
import pickle
import statistics
import sys

import paired_study as study

ROOT = study.STUDY
DIRECTIONS = (("flexion", "前屈"), ("extension", "后伸"),
              ("left_bending", "左侧弯"), ("right_bending", "右侧弯"))
METRICS = (
    ("np_mean_compression", "髓核平均静水压缩应力", "MPa", 3),
    ("posterior_bulge", "纤维环后缘最大外凸", "mm", 2),
    ("posterior_af_peak_stress", "后方纤维环峰值 von Mises 应力", "MPa", 2),
    ("af_abs_principal_strain_p95", "纤维环绝对主应变 P95", "%", 1),
    ("facet_compression_sum", "左右小关节等效压缩力之和", "N", 1),
)
DEFINITIONS = {
    "np_mean_compression": "髓核 -tr(σ)/3 的参考体积加权均值，正值为压缩，负值为拉伸",
    "posterior_bulge": "取后侧外表面，在扣除上下终板之间插值的刚体运动后，取最大向后位移，下限为零",
    "posterior_af_peak_stress": "纤维环后方区域的最大 von Mises 等效应力，分区依据为单元形心的归一化 RAS Y ≤ −1/3",
    "af_abs_principal_strain_p95": "纤维环内各四面体积分点的最大绝对主应变，按参考体积加权取第 95 百分位",
    "facet_compression_sum": "同节段左右小关节所有活动弹簧的轴向压缩力标量相加，张力和未启用弹簧计零",
}
np = study.np


def discover_patients():
    original = set(study.no_cl.read(ROOT / "cohort_preflight.json")["selected"])
    paired = [p.name for p in sorted((ROOT / "cases").iterdir())
              if p.is_dir() and all((p / arm / "results" / ("rom_" + direction)
                                      / "verified_result.json").is_file()
                                     for arm in study.ARMS for direction, _ in DIRECTIONS)]
    assert original.issubset(paired)
    return paired, sorted(set(paired) - original)


def joint_forces(result_dir, raw_dir):
    manifest = study.no_cl.read(result_dir / "manifest.json")
    records = np.loadtxt(raw_dir / "spring_forces.csv", delimiter=",", ndmin=2)
    forces = {int(eid): force for eid, force in records}
    all_springs = manifest["links"] + manifest["facet_springs"]
    assert len(forces) == len(records) and set(forces) == {s["element_id"] for s in all_springs}
    joint_load = {level: 0.0 for level in study.DISCS}
    for spring in manifest["facet_springs"]:
        level = "_".join(spring["name"].split("_", 2)[:2])
        force = forces[spring["element_id"]]
        assert force <= 0.01, (result_dir, spring["element_id"], force)
        joint_load[level] += max(-float(force), 0.0)
    return joint_load


def measure(arm_dir, model, direction):
    name = "rom_" + direction
    result_dir = arm_dir / "results" / name
    raw_dir = result_dir / name
    execution = study.no_cl.read(raw_dir / "execution.json")
    torque = np.array(execution["moment_nmm"])
    assert np.array_equal(torque, 10000 * np.array(study.analysis.MOMENTS[direction]))
    assert execution["compression_n"] == 0 and execution["exit_code"] == 0
    u = np.genfromtxt(raw_dir / "displacement.csv", delimiter=",", usecols=(0, 1, 2))[:len(model["points"])]
    outcomes = study.analysis.outcomes(model, u, raw_dir, save_native_fields=False)
    strain = study.kinematics_guard.assess(model, u)
    af_p95 = {row["disc"]: row["strain_absolute_principal_P95"] * 100
              for row in strain["rows"] if row["tissue"] == "AF"}
    facets = joint_forces(result_dir, raw_dir)
    result = {}
    for level in study.DISCS:
        tissue = outcomes[level]
        result[level] = {
            "np_mean_compression": tissue["NP_reference_volume_weighted_mean_hydrostatic_compression_mpa"],
            "posterior_bulge": tissue["posterior_nonaffine_bulge_mm"],
            "posterior_af_peak_stress": tissue["posterior_AF_peak_von_mises_mpa"],
            "af_abs_principal_strain_p95": af_p95[level],
            "facet_compression_sum": facets[level],
        }
        assert all(math.isfinite(x) for x in result[level].values())
    return result


def read_patient(patient):
    results = {}
    for arm in study.ARMS:
        path = ROOT / "cases" / patient / arm
        with (path / "research_model.pkl").open("rb") as stream:
            model = pickle.load(stream)
        results[arm] = {direction: measure(path, model, direction) for direction, _ in DIRECTIONS}
    rows = []
    for direction, _ in DIRECTIONS:
        for level in study.DISCS:
            own, ref = (results[arm][direction][level] for arm in study.ARMS)
            metrics = {key: {"own_ct": own[key], "dhi_reference": ref[key],
                             "reference_minus_ct": ref[key] - own[key],
                             "absolute_difference": abs(ref[key] - own[key])}
                       for key, *_ in METRICS}
            rows.append({"patient": patient, "direction": direction, "level": level, "metrics": metrics})
    print(f"{patient} complete", flush=True)
    return rows


def difference_stats(values):
    return {
        "n": len(values),
        "mean_absolute_difference": statistics.mean(x["absolute_difference"] for x in values),
        "median_absolute_difference": statistics.median(x["absolute_difference"] for x in values),
        "max_absolute_difference": max(x["absolute_difference"] for x in values),
        "mean_reference_minus_ct": statistics.mean(x["reference_minus_ct"] for x in values),
    }


def summarize(rows):
    stats = {}
    for key, *_ in METRICS:
        stats[key] = {"all": difference_stats([r["metrics"][key] for r in rows]),
                      "by_level_and_direction": {level: {
            direction: difference_stats([r["metrics"][key] for r in rows if r["level"] == level and r["direction"] == direction])
            for direction, _ in DIRECTIONS} for level in study.DISCS}}
    return stats


def fmt(number, precision):
    return f"{number:.{precision}f}"


def plot(result):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator

    for name in ("msyh.ttc", "msyhbd.ttc"):
        font_manager.fontManager.addfont('external_data/' + name)
    plt.rcParams.update({"font.family": "Microsoft YaHei", "axes.unicode_minus": False,
                         "figure.facecolor": "#f7f9fb", "savefig.facecolor": "#f7f9fb"})
    ink, muted = "#183043", "#536678"
    colors = {"flexion": "#007b80", "extension": "#7856a6",
              "left_bending": "#1f63ac", "right_bending": "#bf5b30"}
    fig = plt.figure(figsize=(13.8, 17), layout=None)
    grid = fig.add_gridspec(5, 3, width_ratios=(1.08, 1.08, 1.58),
                            left=.113, right=.962, bottom=.06, top=.859, hspace=.85, wspace=.36)
    fig.text(.084, .967, "腰椎两套模型的力学指标对比", color=ink, weight="bold", size=26)
    cohort = f"{len(result['patients'])} 例（含补算 P15）" if "P15" in result["supplemental_cases"] else f"{len(result['patients'])} 例"
    fig.text(.085, .939, f"{cohort}   ·   10 N·m 纯力矩   ·   同一病例、节段、工况配对",
             color=muted, size=12)
    handles = [Line2D([], [], marker="o", color=colors[key], markersize=6, linestyle="None", label=label)
               for key, label in DIRECTIONS]
    handles.append(Line2D([], [], color="#758a9d", lw=1, linestyle="--", label="两组数值相同"))
    fig.legend(handles=handles, loc="center left", bbox_to_anchor=(.078, .912), ncol=5,
               frameon=False, fontsize=10.5, columnspacing=2, handletextpad=.5, labelcolor=ink)

    rows = result["rows"]
    for i, (key, label, unit, precision) in enumerate(METRICS):
        for col, level in enumerate(study.DISCS):
            ax = fig.add_subplot(grid[i, col])
            relevant = [r for r in rows if r["level"] == level]
            samples = [r["metrics"][key][arm] for r in rows for arm in study.ARMS]
            high = max(samples)
            low = min(samples + [0])
            pad = max((high - low)*.045, 1e-8)
            limits = (low - pad, high + pad)
            ax.set_xlim(limits)
            ax.set_ylim(limits)
            ax.set_aspect("equal", adjustable="box")
            ax.plot(limits, limits, ls="--", c="#758a9d", lw=1.0, zorder=1)
            for direction, _ in DIRECTIONS:
                data = [r["metrics"][key] for r in relevant if r["direction"] == direction]
                ax.scatter([d["own_ct"] for d in data], [d["dhi_reference"] for d in data],
                           s=22, alpha=.76, c=colors[direction], edgecolor="white", linewidth=.4, zorder=2)
            if i == 0:
                ax.set_title(level.replace("_", "–"), loc="center", fontsize=12, weight="bold", color=ink, pad=9)
            ax.xaxis.set_major_locator(MaxNLocator(4))
            ax.yaxis.set_major_locator(MaxNLocator(4))
            ax.set_facecolor("white")
            ax.tick_params(axis="both", color="#a9b8c3", labelcolor=muted, labelsize=8, length=3)
            ax.grid(color="#e7edf1", lw=.7)
            ax.spines[["top", "right"]].set_visible(False)
            ax.spines[["bottom", "left"]].set_color("#cbd5de")
            if col == 0:
                ax.set_ylabel("基准模型 + DHI", color=muted, size=9)
            if i == len(METRICS) - 1:
                ax.set_xlabel("自身 CT 模型", color=muted, size=9)

        table = fig.add_subplot(grid[i, 2])
        table.set_xlim(0, 1)
        table.set_ylim(0, 5)
        table.set_axis_off()
        if i == 0:
            table.set_title("逐工况平均绝对差", loc="left", size=12, weight="bold", color=ink, pad=9)
        table.axhspan(4, 5, color="#e5edf3")
        for k, level in enumerate(study.DISCS):
            table.text(.60 + k*.27, 4.50, level.replace("_", "–"), fontsize=10,
                       color=ink, weight="bold", ha="center", va="center")
        for j, (direction, name) in enumerate(DIRECTIONS):
            table.axhspan(3-j, 4-j, color="#ffffff" if j % 2 == 0 else "#f0f4f7")
            table.text(.08, 3.5-j, name, fontsize=10, color=colors[direction], va="center", weight="bold")
            for k, level in enumerate(study.DISCS):
                amt = result["statistics"][key]["by_level_and_direction"][level][direction]["mean_absolute_difference"]
                suffix = "" if unit == "%" else f" {unit}"
                table.text(.60 + .27*k, 3.5-j, fmt(amt, precision) + suffix,
                           fontsize=10.4, color=ink, va="center", ha="center")

        y = grid[i, 0].get_position(fig).y1 + (.026 if i == 0 else .016)
        fig.text(.084, y, f"{label}（{unit}）", color=ink, size=13, weight="bold")

    fig.text(.084, .027, "散点为逐病例配对。应变绝对差用百分点。小关节力为左右等效弹簧压缩力的标量和。",
             color=muted, size=9.5)
    target = ROOT / "physical_metrics_comparison.png"
    fig.savefig(target, dpi=175)
    plt.close(fig)


def main():
    patients, extra = discover_patients()
    if "--plot-only" in sys.argv:
        plot(study.no_cl.read(ROOT / "physical_metrics_comparison.json"))
        return
    if "--pilot" in sys.argv:
        rows = read_patient("P11")
        for row in rows[:2]:
            print(row)
        return
    with ProcessPoolExecutor(max_workers=4) as pool:
        rows = [row for batch in pool.map(read_patient, patients) for row in batch]
    assert len(rows) == len(patients) * 8
    result = {"patients": patients, "supplemental_cases": extra, "moment_n_m": 10,
              "comparison_measures": {key: {"unit": unit, "label": label, "definition": DEFINITIONS[key]}
                                      for key, label, unit, _ in METRICS},
              "statistics": summarize(rows), "rows": rows}
    study.write(ROOT / "physical_metrics_comparison.json", result)
    plot(result)
    for key, label, unit, precision in METRICS:
        stats = result["statistics"][key]["all"]
        print(label, fmt(stats["mean_absolute_difference"], precision), unit, "max", fmt(stats["max_absolute_difference"], precision))


if __name__ == "__main__":
    main()

