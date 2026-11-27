from pathlib import Path
import html,json
import analysis_engine as a

def render(out):
    out=Path(out);cfg=a.read(out/'configuration.json');geo=a.read(out/'geometry_report.json');review=a.read(out/'geometry_review.json')
    results=a.read(out/'results.json') if (out/'results.json').exists() else None
    rows=''
    for name,v in geo['DHI_inputs'].items():rows+='<tr><td>'+name+'</td><td>%.6f</td><td>%.4f</td></tr>'%(v['target_DHI'],v['height_ratio'])
    detail='尚未计算。'
    if results:
        detail='<pre>'+html.escape(json.dumps(results,ensure_ascii=False,indent=2))+'</pre>'
    text='''<!doctype html><html lang="zh"><meta charset="utf-8"><title>L3–L5 DHI研究模型</title><style>body{font:16px/1.6 system-ui;max-width:1100px;margin:35px auto;background:#f4f6f8;color:#162b40}table{border-collapse:collapse}td,th{padding:8px 18px;border:1px solid #bbb}pre{white-space:pre-wrap;font-size:12px;background:white;padding:20px}</style><h1>L3–L5 DHI自动研究模型</h1><p>固定 L5；按 DHI 比例改变盘高，保留骨形、端板坡度与楔形高度差。DHI=(a+c)/(n+o)，输入单位 mm。</p><table><tr><th>椎间盘</th><th>DHI</th><th>相对基准盘高</th></tr>'''+rows+'''</table><p>材料线弹性，允许有限转动、接触开闭和韧带只受拉。研究工况为500 N面分配压缩＋7.5 N·m；验证工况为无压缩纯10 N·m。两者分别评价。</p><p>本模型是同一参考骨形的参数研究，骨骼刚体、关节面和盘面有简化；输入DHI不代表重建新患者的完整解剖。严重降高导致骨碰撞或初始接触穿透时拒绝计算。既往L3–L4验收不能代替本次L3–L5验证。</p><p>几何文件在 <a href="geometry/">geometry</a>；ANSYS模型与工况在 <a href="FE/">FE</a>。</p><h2>计算结果与审计</h2>'''+detail+'</html>'
    (out/'report.html').write_text(text,encoding='utf8')
