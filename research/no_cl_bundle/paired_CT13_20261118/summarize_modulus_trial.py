"""Audit and plot the DHI-dependent material sensitivity."""
import json
from pathlib import Path
import statistics

import compare_physical_metrics as metrics
study = metrics.study
ROOT = study.STUDY / "DHI_modulus_inverse_20261119"


def render():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    import numpy as np

    result = study.no_cl.read(ROOT / "comparison.json")
    patients = result["patients"]
    font_manager.fontManager.addfont('external_data/msyh.ttc')
    font_manager.fontManager.addfont('external_data/msyhbd.ttc')
    plt.rcParams.update({"font.family": "Microsoft YaHei", "axes.unicode_minus": False})
    fig, axes = plt.subplots(2, 3, figsize=(15.4, 9.0))
    fig.set_facecolor("#f6f8fa")
    fig.subplots_adjust(left=.065, right=.975, bottom=.085, top=.77, wspace=.27, hspace=.46)
    fig.text(.065, .939, "按 DHI 调整模量后，配对差有没有缩小？",
             size=25, color="#17334b", weight="bold")
    fig.text(.066, .89, f'{len(patients)} 例  ·  同一患者两套模型采用相同模量  ·  10 N·m 纯力矩', size=12, color="#536b7e")
    fig.text(.066, .845, "试算规则   纤维环 / 髓核 E = 原模量 × 参考 DHI / 患者 DHI", size=12, color="#17334b")
    directions = [key for key, _ in metrics.DIRECTIONS]
    labels = [label for _, label in metrics.DIRECTIONS]
    before_rows = study.no_cl.read(study.STUDY / "physical_metrics_comparison.json")["rows"]
    before_rows = [row for row in before_rows if row["patient"] in patients]
    colors = ("#a3afbc", "#147b8b")
    for ax, (key, label, unit, precision) in zip(axes.flat, metrics.METRICS):
        before, after = [], []
        for direction in directions:
            before.append(statistics.mean(r["metrics"][key]["absolute_difference"]
                                          for r in before_rows if r["direction"] == direction))
            after.append(statistics.mean(r["metrics"][key]["absolute_difference"]
                                         for r in result["rows"] if r["direction"] == direction))
        x = np.arange(4)
        for offset, values, color, name in ((-.19, before, colors[0], "固定模量"), (.19, after, colors[1], "DHI 调整模量")):
            bars = ax.bar(x + offset, values, .35, color=color, label=name)
            for bar, value in zip(bars, values):
                ax.text(bar.get_x() + bar.get_width()/2, bar.get_height(), f"{value:.{precision}f}",
                        ha="center", va="bottom", size=9, color="#17334b")
        ax.set_title(label, color="#17334b", loc="left", fontsize=12.5, weight="bold", pad=14)
        ax.set_ylabel("平均绝对差 / " + ("百分点" if unit == "%" else unit), color="#536b7e", size=10)
        ax.set_xticks(x, labels)
        ax.set_ylim(0, max(before + after) * 1.25 if max(before + after) > 0 else 1)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color("#cbd5df")
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=.2)
        ax.set_facecolor("#f6f8fa")
        ax.tick_params(length=0, labelcolor="#536b7e", pad=5)
    handles, legends = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, legends, loc="upper right", bbox_to_anchor=(.975, .878),
               frameon=False, ncol=2, fontsize=11)
    table = axes.flat[5]
    table.set_axis_off()
    table.text(0, 1.0, "全部工况的平均绝对差", va="top", size=13, color="#17334b", weight="bold")
    table.text(.66, .85, "固定模量", ha="center", size=10, color="#536b7e")
    table.text(.91, .85, "DHI 调整", ha="center", size=10, color="#147b8b")
    short = ("髓核压缩应力", "后缘外凸", "纤维环峰值应力", "应变 P95", "小关节压缩力")
    for index, ((key, _, unit, precision), label) in enumerate(zip(metrics.METRICS, short)):
        y = .70 - index*.155
        before = result["baseline_statistics"][key]["all"]["mean_absolute_difference"]
        after = result["trial_statistics"][key]["all"]["mean_absolute_difference"]
        table.text(0, y, label + ("（百分点）" if unit == "%" else f"（{unit}）"), size=10, color="#17334b")
        table.text(.66, y, f"{before:.{precision}f}", ha="center", size=11, color="#536b7e")
        table.text(.91, y, f"{after:.{precision}f}", ha="center", size=11, color="#147b8b")
    fig.text(.065, .028, "每根柱合并两个节段。DHI 参考值采用原模型锚点。本图展示探索性材料敏感性试算。",
             color="#536b7e", size=10)
    fig.savefig(ROOT / "modulus_effect_on_absolute_error.png", dpi=175)
    plt.close(fig)


def audit():
    result = study.no_cl.read(ROOT / "comparison.json")
    expected, _ = metrics.discover_patients()
    assert result["patients"] == expected
    assert len(result["rows"]) == 8*len(expected)
    checks = []
    for patient in expected:
        material_hashes = []
        for arm in study.ARMS:
            dest = ROOT / "cases" / patient / arm
            materials = study.no_cl.read(dest / "materials.json")
            material_hashes.append(study.digest(dest / "materials.json"))
            assert study.no_cl.read(dest / "condensed/verification.json")["passed"]
            complete = study.no_cl.read(dest / "completed.json")
            assert complete["source_model_sha256"] == study.digest(study.STUDY / "cases" / patient / arm / "research_model.pkl")
            for direction, _ in metrics.DIRECTIONS:
                case = dest / "results" / ("rom_" + direction)
                native = study.no_cl.read(case / "verified_result.json")
                assert native["active_state_consistent"] and native["linear_equation_checks_passed"]
                inp = (case / "model.inp").read_text("ascii")
                for index, level in enumerate(study.DISCS):
                    ratio = materials[level]["AF_NP_modulus_multiplier"]
                    scale = study.no_cl.read(study.PARAMETERS)["disc_E_scale"][index]
                    for role, tissue, base in ((3, "AF", 3), (4, "NP", 1), (5, "EP", 24)):
                        mid = 100 + 10*index + role
                        lines = [line for line in inp.splitlines() if line.startswith(f"MP,EX,{mid},")]
                        actual = float(lines[-1].split(",")[-1])
                        target = base * scale * (ratio if tissue != "EP" else 1)
                        assert abs(actual - target) < 1e-10
                checks.append({"patient": patient, "arm": arm, "direction": direction, "passed": True})
        assert len(set(material_hashes)) == 1
    study.write(ROOT / "audit.json", {"patients": len(expected), "native_endpoint_count": len(checks),
                                     "AF_NP_law_verified": True, "EP_DHI_invariant_verified": True,
                                     "both_arms_same_materials": True, "checks": checks})
    render()
    print({key: {"before": result["baseline_statistics"][key]["all"]["mean_absolute_difference"],
                 "after": result["trial_statistics"][key]["all"]["mean_absolute_difference"]}
           for key, *_ in metrics.METRICS})


if __name__ == "__main__":
    audit()

