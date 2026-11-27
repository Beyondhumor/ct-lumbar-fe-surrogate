"""Local entry page showing separate geometry, solution and ROM evidence."""
from pathlib import Path
import html,json

def render(root):
    root=Path(root);rows=[]
    for run in (root/'runs').glob('*'):
        if run.name.startswith('CT_neutral'):continue
        if not (run/'configuration.json').is_file() or not (run/'report.html').is_file():continue
        cfg=json.loads((run/'configuration.json').read_text(encoding='utf8'))
        if float(cfg.get('reference_L45_offset_mm',0))!=0 or float(cfg.get('L45_reference_stiffness_scale',1))!=1:continue
        result=json.loads((run/'results.json').read_text(encoding='utf8')) if (run/'results.json').is_file() else {}
        state='模型已生成；尚无合格计算结果'
        if result:state='原生计算及质量检查通过' if result.get('all_computed_quality_passed') else '未完成或质量检查失败，请查看证据'
        elif any((run/'FE/cases').glob('*/execution.json')):state='已启动求解；尚未完成质量检查'
        rows.append((run.stat().st_mtime,run.name,cfg.get('mode',''),state))
    rows.sort(reverse=True)
    body=''.join('<tr><td><a href="runs/'+html.escape(name)+'/report.html">'+html.escape(name)+'</a></td><td>'+('计划书工况' if mode=='study' else '纯力矩ROM对照')+'</td><td>'+state+'</td></tr>' for _,name,mode,state in rows[:16])
    page='''<!doctype html><html lang="zh"><meta charset="utf-8"><title>SpineDHI L3–L5</title><style>body{font:17px/1.7 system-ui;max-width:1150px;margin:45px auto;padding:0 25px;color:#19374b;background:#f4f7f8}section{background:white;padding:22px;margin:20px 0;border-radius:10px}table{width:100%;border-collapse:collapse;font-size:14px}td,th{padding:10px;border-bottom:1px solid #d3dce1;text-align:left}a{color:#086989}code{background:#edf2f5;padding:3px}</style><h1>SpineDHI · L3–L5 DHI自动研究模型</h1><section><p>双击本文件夹中的 <b>启动DHI建模.cmd</b>，分别输入两个节段的a、c、n、o（mm），先生成模型预览，或直接生成并调用ANSYS。</p><p>DHI=(a+c)/(n+o)，按相对基准DHI调整盘高，固定L5，保留骨形与楔形高度差。默认沿用原CT骨骼中立位，L4–L5不额外增加间隔，材料不随DHI变化。</p><p><a href="使用说明.txt">使用说明与结果定义</a> · <a href="inputs/">示例参数</a> · <a href="verification/">验证记录</a> · <a href="runs/">全部运行文件</a></p></section><section><h2>判读原则</h2><p>优先保留原骨形和真实骨性限位。四方向纯力矩ROM与健康参考均值的差异如实输出，仅作对照。质量验收检查原生完整载荷、力和力矩平衡、网格、刚体运动、接触和韧带。报告明确区分已生成、求解完成和质量检查通过。</p><p>计划书工况：站立500N及500N＋7.5N·m前后、左右弯曲。材料线弹性，允许接触开闭、韧带只受拉及有限转动。骨骼采用刚体研究简化，当前不输出骨应力；不作临床风险预测。</p></section><section><h2>原CT中立位运行记录</h2><table><tr><th>运行报告</th><th>工况</th><th>状态</th></tr>'''+body+'''</table><p>调试记录也保留在runs中；未完成和QA失败记录不作为合格结果。页面状态在生成报告时更新。</p></section></html>'''
    (root/'index.html').write_text(page,encoding='utf8')
