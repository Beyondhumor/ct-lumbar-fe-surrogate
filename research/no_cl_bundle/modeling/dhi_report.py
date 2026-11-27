"""Readable measured-output report, plus machine-readable summary CSV."""
from pathlib import Path
import html,json,csv
import analysis_engine as a

def fmt(v,n=3):return '—' if v is None else ('%.*f'%(n,float(v)))

def render(out):
    out=Path(out);cfg=a.read(out/'configuration.json');geo=a.read(out/'geometry_report.json')
    results=a.read(out/'results.json') if (out/'results.json').exists() else None
    rows=''
    for name,v in geo['DHI_inputs'].items():
        measure=v['measurements_mm'];rows+='<tr><td>'+name+'</td>'+''.join('<td>'+fmt(measure[k],2)+'</td>' for k in ['a','c','n','o'])+'<td>%.6f</td><td>%.4f</td></tr>'%(v['target_DHI'],v['height_ratio'])
    data=[];table='';status='模型已生成，尚未计算';checks=''
    if not results:
        executions=[a.read(p) for p in (out/'FE/cases').glob('*/execution.json')]
        if any(v.get('status')=='running' for v in executions):status='ANSYS正在计算；尚未完成质量检查'
        elif executions:status='求解已有执行记录；尚无通过质量检查的完整结果'
        if (out/'initial_contact_preflight.json').exists() and not a.read(out/'initial_contact_preflight.json').get('passed'):
            status='初始接触检查未通过；未启动结构加载'
    if results:
        mode=a.read(out/'protocol.json')['study_mode']
        status='计算质量检查：'+('全部通过' if results['all_computed_quality_passed'] else '存在未完成或质量检查未通过的工况')
        for name,v in results['cases'].items():
            for disc in ['L3_L4','L4_L5']:
                rom=v.get('ROM',{}).get(disc,{});metric=v.get('outcomes',{}).get(disc,{})
                row={'case':name,'disc':disc,'DHI':geo['DHI_inputs'][disc]['target_DHI'],
                    'computed':v.get('completed',False),'quality_passed':v.get('quality_passed',False),
                    'ROM_deg':rom.get('ROM_deg'),'ROM_from_preload_deg':rom.get('ROM_from_compression_preload_deg'),
                    'pure_10Nm_reference_deg':rom.get('pure_10Nm_reference_deg') if mode=='validation' else None,
                    'ROM_band_passed':rom.get('reference_band_passed'),**metric}
                data.append(row);verdict='通过' if v.get('quality_passed') else '未完成/QA失败'
                if mode=='validation':verdict+='；ROM '+('在工程对照带内' if rom.get('reference_band_passed') else '偏离工程对照带（仅对照）')
                table+='<tr><td>'+a.LABEL[name]+'</td><td>'+disc+'</td>'
                table+=''.join('<td>'+fmt(row.get(key))+'</td>' for key in ['ROM_deg','ROM_from_preload_deg','pure_10Nm_reference_deg',
                    'posterior_AF_peak_von_mises_mpa','NP_reference_volume_weighted_mean_von_mises_mpa',
                    'NP_reference_volume_weighted_mean_hydrostatic_compression_mpa','posterior_nonaffine_bulge_mm','AF_max_principal_elastic_strain_percent'])
                table+='<td>'+verdict+'</td></tr>'
            field=out/'FE/cases'/name/'native_result_fields.png'
            if field.exists():
                base='FE/cases/'+name+'/'
                checks+='<div class="box"><h2>'+a.LABEL[name]+' · 原生结果云图</h2><p>变形倍率1。图示应力为单元均值；表内峰值直接从未跨单元平均结果提取。'+('质量检查已通过。' if v.get('quality_passed') else '此工况质量未通过，云图仅用于排错。')+' <a href="'+base+'deformed_results.vtu">下载含结果VTU</a></p><img src="'+base+'native_result_fields.png"></div>'
            checks+='<details><summary>'+a.LABEL[name]+' · 原生完成与质量审计</summary><pre>'+html.escape(json.dumps(v,ensure_ascii=False,indent=2))+'</pre></details>'
        if data:
            keys=list(dict.fromkeys(k for row in data for k in row))
            with (out/'results_summary.csv').open('w',encoding='utf-8-sig',newline='') as f:
                writer=csv.DictWriter(f,fieldnames=keys);writer.writeheader();writer.writerows(data)
    study=cfg['mode']=='study';mode_text='500 N压缩＋7.5 N·m；先预压缩再叠加力矩，角度是结果' if study else '无压缩纯10 N·m；用于与既定ROM参考范围比较'
    calibration=geo.get('level_reference_calibration',{}).get('L4_L5_stiffness_scale',1.)
    pose=geo.get('reference_neutral_pose',{}).get('additional_L45_separation_z_mm',0.)
    protocol=a.read(out/'protocol.json')
    requested='、'.join(a.LABEL[name] for name in protocol['loads'])
    neutral_text='先检查零外载平衡，再施加压缩和弯矩；ROM相对原生零外载平衡态计算。' if protocol.get('solve_neutral_equilibrium',True) else '以无预应力的未加载几何为中立零点；不额外求解零载阶段，ROM相对此中立态计算。'
    text='''<!doctype html><html lang="zh"><meta charset="utf-8"><title>L3–L5 DHI研究模型</title><style>body{font:16px/1.6 system-ui;max-width:1450px;margin:35px auto;padding:0 24px;background:#f4f6f8;color:#162b40}table{border-collapse:collapse;font-size:13px;background:white;width:100%}td,th{padding:9px;border:1px solid #ccd3d9;text-align:left}th{background:#e4ebf1}pre{white-space:pre-wrap;font-size:11px;background:white;padding:15px}.box{background:white;border-radius:8px;padding:20px;margin:15px 0}.state{font-size:21px;font-weight:650;color:#876119}img{width:100%;background:white}a{color:#18769b}details{margin:14px 0}h1{font-size:28px}</style><h1>L3–L5 DHI自动研究模型</h1><p class="state">'''+status+'''</p><div class="box"><b>当前工况：</b>'''+mode_text+'''<p>固定 L5，按相对 DHI 比例改变盘高；保留骨形、端板坡度和楔形高度差。DHI=(a+c)/(n+o)，a/c/n/o输入单位为mm。材料参数保持基准值。L4–L5固定基准刚度系数：'''+str(calibration)+'''；这是参考标定，不是患者实测材料参数。</p><table><tr><th>椎间盘</th><th>a</th><th>c</th><th>n</th><th>o</th><th>DHI</th><th>相对基准盘高</th></tr>'''+rows+'''</table></div><div class="box"><h2>实际生成模型</h2><p><a href="model_preview.html">打开可旋转三维模型</a> · <a href="geometry/">STL与VTU文件</a> · <a href="FE/">ANSYS输入、连接、荷载与RST</a></p><img src="model_preview.png" alt="实际模型三视图"></div>'''
    shift=geo.get('original_CT_bone_shifts_z_mm',{})
    text+='<div class="box"><b>材料与求解方式：</b>材料为线弹性；整体采用含接触的非线性静力求解，处理关节开闭、韧带只受拉及有限转动。站立压缩和纯力矩各一个加载阶段；500N+7.5N·m弯曲为先压缩、再保持压力加力矩两个阶段。自动子步是求解器细分的加载增量。ANSYS的TIME只表示静力加载进度，不是物理时间；不作动态或循环加载分析。</div>'
    text+='<div class="box"><b>参考中立位：</b>'+('以原始CT骨骼位置为基准，不为ROM拟合额外拉大L4–L5间隔。' if abs(pose)<1e-10 else '本试验基准L4–L5相对原CT额外增加 '+fmt(pose,2)+' mm间隔，不是原CT中立位。')+'输入DHI后，当前模型骨骼沿RAS-Z平移：'+ '，'.join(level+' '+fmt(shift.get(level),4)+' mm' for level in ['L3','L4','L5'])+'；骨形不变，保留骨性限位。'+neutral_text+'<a href="https://pubmed.ncbi.nlm.nih.gov/2603060/">Yamamoto等尸体实验</a>的均值及本项目±20%工程对照带仅供比较，不是患者正常范围，也不作为计算验收门槛。每个已计算工况检查实际骨外形在中立态和最终受载姿态下是否穿透。</div>'
    text+='<div class="box"><b>骨接触的数值容差：</b>源分割骨面有微小初始重叠。只有全骨双向采样通过0.075 mm容差后，才使用标准可分离接触的KEYOPT(9)=1忽略初始重叠造成的预压力；原始骨节点及开放间隙保留。骨接触另检查数值闭合穿透≤0.002 mm及最终全骨实际穿透≤0.075 mm。接触由原分割骨面建立，不能据此直接作临床骨撞击诊断。'+('' if not results else '本运行的具体算法、容差与质量结果见下方逐工况审计。')+'</div>'
    if not protocol.get('solve_neutral_equilibrium',True):
        text+='<div class="box"><b>中立参考的定义：</b>以未加载、无预应力的初始几何为中立零点，不另做零外载求解；neutral_displacement.csv保存解析零位移，并非额外的原生求解结果。骨初始重叠的预压力按上述规则排除，软骨间隙和韧带中立参考长度均保留。</div>'
    if table:
        text+='''<div class="box"><h2>结果</h2><p>ROM分列中立态总转角、相对压缩预载转角；纯10N·m参考值仅供验证工况使用。QA失败的数值不作为合格结果。<a href="results_summary.csv">下载结果CSV</a></p><div style="overflow:auto"><table><tr><th>工况</th><th>节段</th><th>ROM/°</th><th>相对预载/°</th><th>10Nm参考/°</th><th>后AF峰值VM/MPa</th><th>NP平均VM/MPa</th><th>NP平均静水压缩/MPa</th><th>后突/mm</th><th>AF最大主应变/%</th><th>状态</th></tr>'''+table+'</table></div></div>'
    if (out/'DHI_comparison.json').exists():
        comparison=a.read(out/'DHI_comparison.json');groups={}
        from comparison import METRIC_LABELS
        for row in comparison['rows']:groups.setdefault((row['disc'],row['metric']),{})[row['case']]=row
        body=''
        comparison_cases=list(dict.fromkeys(row['case'] for row in comparison['rows']))
        for (disc,metric),values in groups.items():
            body+='<tr><td>'+disc+'</td><td>'+METRIC_LABELS[metric]+'</td>'
            for case in comparison_cases:
                row=values.get(case,{})
                body+='<td>'+fmt(row.get('difference'))+' / '+fmt(row.get('difference_percent'),1)+'%</td>'
            body+='</tr>'
        text+='<div class="box"><h2>与原骨形基准的DHI配对比较</h2><p>表中为新模型减去基准的绝对变化 / 相对变化。已核对共同骨形、载荷、材料、韧带和接触本构，两组结果均通过质量检查。这是单一骨形的几何敏感性，不是患者队列规律或临床风险预测。<a href="DHI_comparison.csv">下载完整配对数据</a></p><table><tr><th>节段</th><th>指标</th>'+''.join('<th>'+a.LABEL[name]+'</th>' for name in comparison_cases)+'</tr>'+body+'</table></div>'
    text+='''<div class="box"><h2>范围与定义</h2><p>本模型是同一参考骨形的参数研究，骨骼为刚体，盘面和关节面包含研究简化。材料线弹性，允许有限转动、接触开闭和韧带只受拉。已有L3–L4验收不能代替完整L3–L5验证；改变DHI后不强行把ROM调回健康均值。</p><p>应力和应变采用ANSYS原生ERESX,NO积分点复制结果，不跨单元平均。后方应力区域按AF单元中心的归一化RAS-Y≤−1/3选取；NP均值按参考体积加权。后突量扣除了上下端板插值刚体运动。骨应力不适用于当前刚体骨模型。较大应变下，线弹性材料的物理适用性需另作评估。</p><p>500 N按真实L3上端加载面面积分配，力矩由同一刚性面的控制点施加纯力偶。采用全局垂直死载，平衡使用变形后力臂。降低盘高出现骨碰撞或初始关节穿透时拒绝模型；不重置间隙来掩盖问题。</p><p>原生命令依据：<a href="https://ansyshelp.ansys.com/public/Views/Secured/corp/v242/en/ans_cmd/Hlp_C_ERESX.html">ANSYS ERESX</a>、<a href="https://ansyshelp.ansys.com/public/Views/Secured/corp/v242/en/ans_cmd/Hlp_C_PRESOL.html">PRESOL</a>。</p></div><h2>逐工况审计</h2>'''+checks+'</html>'
    text=text.replace('<div class="box"><b>当前工况：</b>','<div class="box"><p><b>本运行请求：</b>'+requested+'；共'+str(len(protocol['loads']))+'项。全部通过仅指这'+str(len(protocol['loads']))+'项通过。</p><b>加载方案：</b>',1)
    if protocol.get('bone_contact_proxy_cleanup'):
        old='源分割骨面有微小初始重叠。只有全骨双向采样通过0.075 mm容差后，才使用标准可分离接触的KEYOPT(9)=1忽略初始重叠造成的预压力；原始骨节点及开放间隙保留。'
        new='本运行仅清理FE从面代理节点中≤0.075 mm的初始微相交，将其投影到原始对侧主骨面。完整CT骨形、原始主目标面及初始开放节点保持原样。采用KEYOPT(9)=0，避免忽略初始穿透形成的旋转偏移区。每个修改节点的前后坐标保存在geometry_report.json中。'
        assert text.count(old)==1;text=text.replace(old,new)
    if len(protocol['loads'])==1 and 'standing' in protocol['loads']:
        text=text.replace(mode_text,'500 N单独压缩；本运行没有施加弯矩',1)
    if protocol.get('compression_method')=='disc_center_follower':
        old='500 N按真实L3上端加载面面积分配，力矩由同一刚性面的控制点施加纯力偶。采用全局垂直死载，平衡使用变形后力臂。'
        replacement='本运行采用500 N端板中心连接随动压缩近似：各盘上下端板中心点刚性耦合到对应椎骨，加载器恒张力500 N、轴向附加刚度K=0；它们是外部加载设备，不是韧带或组织。L3上端面竖直节点力为零，7.5 N·m纯力矩仍施于既有L3刚体控制点。平衡按变形后的加载器力方向和力臂计算。该中心连接路径未按个体旋转中心优化。<a href="https://doi.org/10.1186/s13018-022-03143-z">中心耦合点与500 N随动加载的方法参考</a>。'
        assert text.count(old)==1;text=text.replace(old,replacement)
        text=text.replace('500 N压缩＋7.5 N·m；先预压缩再叠加力矩，角度是结果','500 N中心连接随动压缩＋7.5 N·m；先预压缩再叠加力矩，角度是结果')
    (out/'report.html').write_text(text,encoding='utf8')
    from catalog import render as catalog
    catalog(out.parent.parent)
