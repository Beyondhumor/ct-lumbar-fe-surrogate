"""Export paired ROM, numerical and geometric QA, and the agreement report."""
import csv
from html import escape
from pathlib import Path
import statistics

import paired_study as study

ROOT = study.STUDY
DIRECTIONS = {"flexion": "前屈", "extension": "后伸", "left_bending": "左侧弯", "right_bending": "右侧弯"}
ARMS = study.ARMS
ARM_NAMES = {"own_ct": "患者自身 CT", "dhi_reference": "P02 基准 + 患者 DHI"}
FIELDS = ("patient", "direction", "segment", "ROM_deg", "native_verified", "T10_pass",
          "loaded_bone_pass", "requires_finite_motion_check", "max_sampled_bone_intrusion_mm",
          "relative_result_path", "relative_postsolve_QA_path")


def csv_write(filename, columns, rows):
    out = ROOT / filename
    tmp = out.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(out)


def endpoint(patient, arm, direction):
    path = ROOT / "cases" / patient / arm / "results" / ("rom_" + direction)
    result_path = path / "verified_result.json"
    if not result_path.exists():
        return None
    result = study.no_cl.read(result_path)
    qa_path = path / "postsolve_qa.json"
    qa = study.no_cl.read(qa_path) if qa_path.exists() else {}
    collision = qa.get("loaded_geometry", {})
    depths = [segment["max_confirmed_intrusion_mm"] for segment in collision.get("discs", [])]
    return {
        "result": result["ROM"],
        "native_verified": bool(result.get("linear_equation_checks_passed") and result.get("active_state_consistent")),
        "T10_pass": qa.get("quadratic_mesh", {}).get("passed"),
        "loaded_bone_pass": collision.get("passed"),
        "requires_finite_motion_check": qa.get("kinematic_applicability", {}).get("requires_finite_motion_verification"),
        "max_sampled_bone_intrusion_mm": max(depths, default=None),
        "relative_result_path": result_path.relative_to(ROOT).as_posix(),
        "relative_postsolve_QA_path": qa_path.relative_to(ROOT).as_posix() if qa_path.exists() else "",
    }


def report():
    cohort = study.no_cl.read(ROOT / "cohort_preflight.json")
    selected = cohort["selected"]
    all_rows = {arm: [] for arm in ARMS}
    paired = []
    for patient in selected:
        for direction in DIRECTIONS:
            simulations = {arm: endpoint(patient, arm, direction) for arm in ARMS}
            for segment in study.DISCS:
                matched = {}
                for arm, answer in simulations.items():
                    if not answer:
                        continue
                    row = {key: value for key, value in answer.items() if key != "result"}
                    row.update(patient=patient, direction=direction, segment=segment,
                               ROM_deg=answer["result"][segment]["ROM_deg"])
                    matched[arm] = row
                    all_rows[arm].append(row)
                if len(matched) != 2:
                    continue
                own, ref = (matched[arm] for arm in ARMS)
                delta = ref["ROM_deg"] - own["ROM_deg"]
                passed = all(case["native_verified"] is True and case["T10_pass"] is True
                             and case["loaded_bone_pass"] is True for case in matched.values())
                finite = all(case["requires_finite_motion_check"] is False for case in matched.values())
                paired.append(dict(patient=patient, direction=direction, segment=segment,
                                   own_CT_ROM_deg=own["ROM_deg"], reference_DHI_ROM_deg=ref["ROM_deg"],
                                   reference_minus_CT_deg=delta, absolute_difference_deg=abs(delta),
                                   reference_minus_CT_percent=100 * delta / own["ROM_deg"] if own["ROM_deg"] >= .5 else None,
                                   both_native_verified=own["native_verified"] and ref["native_verified"],
                                   both_loaded_mesh_and_bone_pass=passed,
                                   both_within_small_motion_screen=finite,
                                   own_CT_max_sampled_bone_intrusion_mm=own["max_sampled_bone_intrusion_mm"],
                                   reference_max_sampled_bone_intrusion_mm=ref["max_sampled_bone_intrusion_mm"]))
    for arm in ARMS:
        csv_write(arm + "_ROM.csv", FIELDS, all_rows[arm])
    keys = ("patient", "direction", "segment", "own_CT_ROM_deg", "reference_DHI_ROM_deg",
            "reference_minus_CT_deg", "absolute_difference_deg", "reference_minus_CT_percent",
            "both_native_verified", "both_loaded_mesh_and_bone_pass", "both_within_small_motion_screen",
            "own_CT_max_sampled_bone_intrusion_mm", "reference_max_sampled_bone_intrusion_mm")
    csv_write("paired_ROM.csv", keys, paired)
    rows = []
    for direction in DIRECTIONS:
        for segment in study.DISCS:
            subset = [row for row in paired if row["direction"] == direction and row["segment"] == segment]
            for scope in ("all_native", "both_loaded_mesh_and_bone_pass"):
                values = [r["reference_minus_CT_deg"] for r in subset
                          if r["both_native_verified"] and (scope == "all_native" or r[scope])]
                mean = statistics.mean(values) if values else None
                sd = statistics.stdev(values) if len(values) > 1 else None
                rows.append(dict(direction=direction, segment=segment, scope=scope, n=len(values),
                                 mean_bias_deg=mean, MAE_deg=statistics.mean(abs(x) for x in values) if values else None,
                                 max_abs_deg=max(map(abs, values), default=None),
                                 lower_agreement_deg=mean - 1.96 * sd if sd is not None else None,
                                 upper_agreement_deg=mean + 1.96 * sd if sd is not None else None))
    csv_write("agreement_by_direction_and_level.csv", list(rows[0]), rows)

    complete = sum(sum(row["patient"] == p for row in paired) == 8 for p in selected)
    passed = sum(row["both_loaded_mesh_and_bone_pass"] for row in paired)
    fit = sum(row["both_loaded_mesh_and_bone_pass"] and row["both_within_small_motion_screen"] for row in paired)
    if paired:
        discrepancies = [r["absolute_difference_deg"] for r in paired]
        worst = max(paired, key=lambda row: row["absolute_difference_deg"])
        valid_gaps = [r["absolute_difference_deg"] for r in paired if r["both_loaded_mesh_and_bone_pass"]]
        summary = {"selected_patients": selected, "completed_patients": complete, "paired_rows": len(paired),
                   "target_paired_rows": 104, "both_loaded_geometry_pass_rows": passed,
                   "geometry_and_kinematic_screen_pass_rows": fit, "all_mean_abs_deg": statistics.mean(discrepancies),
                   "all_median_abs_deg": statistics.median(discrepancies),
                   "geometry_pass_max_abs_deg": max(valid_gaps, default=None),
                   "geometry_pass_mean_abs_deg": statistics.mean(valid_gaps) if valid_gaps else None, "worst": worst}
    else:
        summary = {"selected_patients": selected, "completed_patients": 0, "paired_rows": 0}
    study.write(ROOT / "summary.json", summary)

    fmt = lambda x: "—" if x is None else f"{x:.2f}"
    table = []
    for row in rows:
        interval = f'{fmt(row["lower_agreement_deg"])} 至 {fmt(row["upper_agreement_deg"])}'
        values = [DIRECTIONS[row["direction"]], row["segment"].replace("_", "–"),
                  "原生数值核验" if row["scope"] == "all_native" else "另通过加载后几何检查",
                  str(row["n"]), fmt(row["mean_bias_deg"]), fmt(row["MAE_deg"]), fmt(row["max_abs_deg"]), interval]
        table.append("<tr>" + "".join(f"<td>{escape(v)}</td>" for v in values) + "</tr>")
    qc = []
    for item in cohort["preflight"]:
        patient = item["patient"]
        status = "纳入" if patient in selected else ("候补" if all(item[arm] for arm in ARMS) else "几何预检未通过")
        ratios = [fmt(item["height_ratios"][d]) for d in study.DISCS]
        cells = [patient, status, "、".join(ratios), "有" if item["interpolated_CT_slices"] else "无"]
        cell_html = "".join(f"<td>{escape(v)}</td>" for v in cells)
        for arm in ARMS:
            arm_root = ROOT / "cases" / patient / arm
            link_target = "model_preview.html" if (arm_root / "model_preview.html").is_file() else "preflight.json"
            label = "模型预览" if link_target.endswith(".html") else "质控记录"
            cell_html += f'<td><a href="cases/{patient}/{arm}/{link_target}">{label}</a></td>'
        qc.append("<tr>" + cell_html + "</tr>")
    finding = ""
    if paired:
        finding = (f'<p>全部原生配对的平均绝对差 {summary["all_mean_abs_deg"]:.2f}°，'
                   f'中位绝对差 {summary["all_median_abs_deg"]:.2f}°。最大差 {worst["absolute_difference_deg"]:.2f}°，'
                   f'见 {worst["patient"]} {worst["segment"].replace("_", "–")} {DIRECTIONS[worst["direction"]]}。'
                   f'两套加载后模型均通过 T10 与骨面检查的配对有 {passed} 条，其中 {fit} 条也通过小运动适用性筛查。</p>')
    page = f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><title>无 CL 模型 · 患者配对有限元</title>
<style>body{{font:16px/1.65 system-ui,sans-serif;max-width:1090px;margin:36px auto;padding:0 18px;color:#203333;background:#fafbf9}}h1,h2{{line-height:1.2}}a{{color:#09675d}}table{{border-collapse:collapse;width:100%}}th,td{{border-bottom:1px solid #d4ded9;padding:6px 10px;text-align:left}}th{{background:#e6efeb}}tr:hover{{background:#f1f7f4}}</style>
</head><body><h1>无 CL 模型的患者配对有限元</h1>
<p>目标 13 例。采用实际测量值计算两节段 DHI。参考 P02 排除出独立病例。同一例的自身 CT 与 P02 基准加实测 DHI 分别建模、凝聚刚度并由 MAPDL 验证各终态。当前完整 {complete}/13 例，ROM 配对 {len(paired)}/104 条。</p>{finding}
{('<p><strong>阶段判断</strong>　两条建模路线目前不具备替代依据。当前配对没有同时通过加载后几何和小运动适用性筛查，本轮停在方法对照。</p>' if complete == 13 and fit == 0 else '')}
<p><a href="own_ct_ROM.csv">个性化 ROM</a> · <a href="dhi_reference_ROM.csv">基准参数化 ROM</a> · <a href="paired_ROM.csv">逐项配对差</a> · <a href="agreement_by_direction_and_level.csv">分节段分工况汇总</a> · <a href="cohort_preflight.json">队列及筛选记录</a> · <a href="native_FE_file_index.csv">原生有限元文件索引</a></p>
<h2>按工况和节段比较</h2>
<p><a href="ROM_agreement.png">打开八个工况与节段的差值图</a></p>
<table><thead><tr><th>工况</th><th>节段</th><th>纳入范围</th><th>例数</th><th>平均偏差 °</th><th>平均绝对差 °</th><th>最大绝对差 °</th><th>描述性一致性界限 °</th></tr></thead><tbody>{''.join(table)}</tbody></table>
<p>差值方向为基准减自身 CT。原生数值核验包括平衡、弹簧开闭及凝聚与整模位移一致性。加载后几何检查包括 T10 雅可比与 0.075 mm 骨面采样侵入门槛。小运动适用性筛查另外检查主应变 P95 与髓核体积线性化差。相对差以自身 CT ROM 为分母，其值低于 0.5° 时仅列绝对差。分工况和节段计算平均偏差 ±1.96 个样本标准差；小样本下界限用于描述。每个分组以患者为单位。旧 ±20% 带只用于旧模型校准。本次没有预先约定工程容差，报告保留具体误差及几何质控供适用性判断。 <a href="https://www-users.york.ac.uk/~mb55/meas/ba.htm">Bland–Altman 方法</a></p>
<h2>病例与几何</h2>
<table><thead><tr><th>病例</th><th>状态</th><th>盘高比 L3–L4、L4–L5</th><th>CT 插层</th><th>自身 CT</th><th>基准 + DHI</th></tr></thead><tbody>{''.join(qc)}</tbody></table>
<p>使用相同冻结材料、韧带/关节力学规律、L5 固定和 L3 纯力矩 ±10 N·m。刚性 CT 骨、理想化椎间盘与软关节、推断的韧带锚点。参数化路线仅按相对 DHI 垂直改变盘高并保留参考楔形。计算保留原生 RST、位移、应力/应变和力输出。CT 路线使用同患者自有分割与拟合解剖。部分旧骨面曾修整，本轮 P22、P25、P28 按同患者标签重建骨面并重新投影非 CL 锚点，保留原 CT 骨位和既有软关节、椎间盘几何。P05 源 CT 有插层。除 P11 以外，入组病例至少一个节段超出原三档展示范围。加载后骨面筛查使用两组各自的表面，检查未通过的 ROM 为模型诊断数值。此分析检验两条建模路线的一致性，患者实际力学与临床风险仍需独立验证。</p></body></html>"""
    (ROOT / "report.html").write_text(page, encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    report()

