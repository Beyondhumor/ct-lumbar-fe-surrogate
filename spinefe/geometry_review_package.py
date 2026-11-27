"""Prepare the one-case geometry inspection delivery, without solver claims."""
from pathlib import Path
import argparse,json,shutil,zipfile
import numpy as np
from .common import require,write_json,fingerprint

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--root',required=True);a=parser.parse_args();root=Path(a.root).resolve()
    workspace=Path(__file__).resolve().parents[1];run=json.loads((root/'run.json').read_text(encoding='utf-8'));require(run['status']=='geometry_complete','Geometry incomplete')
    parts=json.loads((root/'parts.json').read_text(encoding='utf-8'));surfaces=json.loads((root/'surface_quality.json').read_text(encoding='utf-8'))
    fits=json.loads((root/'endplate_fit.json').read_text(encoding='utf-8'));attachments=json.loads((root/'attachment_quality.json').read_text(encoding='utf-8'))
    interfaces=json.loads((root/'interface_surface_quality.json').read_text(encoding='utf-8'))
    data=np.load(root/'mesh/mesh.npz');x=data['points'][data['cells']]
    det=np.linalg.det(np.stack([x[:,1]-x[:,0],x[:,2]-x[:,0],x[:,3]-x[:,0]],-1))
    require(np.all(det>0),'Inverted or zero-volume tetrahedron')
    quality={'case_id':run['case_id'],'scope':'geometry inspection only','solver_run':False,'neural_inference_repeated':False,
             'new_bone_reconstruction':True,'new_SolidWorks_CAD':True,'case09_geometry_reused':False,
             'bones':3,'disc_and_endplate_solids':8,'cartilage_estimate_pads':4,'ligament_estimate_envelopes':22,
             'mesh_nodes':len(data['points']),'tetrahedra':len(data['cells']),'nonpositive_volume_tetrahedra':int(np.count_nonzero(det<=0)),
             'all_34_soft_tissue_surfaces_watertight':all(p['watertight'] for p in parts),
             'max_ligament_endpoint_distance_mm':max(p['distance_mm'] for p in attachments),
             'native_CAD_endplate_bone_fit_p95_range_mm':[min(v['p95_distance_mm'] for v in fits),max(v['p95_distance_mm'] for v in fits)],
             'native_CAD_endplate_bone_fit_local_max_mm':max(v['max_distance_mm'] for v in fits),
             'mesh_interface_fit_max_p95_mm':max(v['p95_mm'] for v in interfaces),
             'mesh_interface_fit_local_max_mm':max(v['max_mm'] for v in interfaces),
             'surface_volume_change_range_fraction':[min(v['volume_change_fraction'] for v in surfaces.values()),max(v['volume_change_fraction'] for v in surfaces.values())],
             'patient_soft_tissues_measured':False,'geometry_acceptance':'pending user inspection','ROM_validation':'not performed',
             'html_interaction_QA':'not executed: browser automation policy blocks local file URLs; actual rendered geometry images verified',
             'generic_code_repairs':['Gmsh ellipse major/minor axis convention handled without anatomical coordinate changes',
                                     'Visible articular sheet used consistently for ray projection instead of querying the entire bone']}
    write_json(root/'quality_summary.json',quality)
    portable=[]
    for p in parts:
        p=dict(p)
        if 'step' in p:
            path=Path(p['step']);require(path.is_file() and path.with_suffix('.SLDPRT').is_file(),'Missing native component')
            p['step']=path.relative_to(root).as_posix();p['native_part']=path.with_suffix('.SLDPRT').relative_to(root).as_posix()
            p['step_sha256']=fingerprint(path);p['native_sha256']=fingerprint(path.with_suffix('.SLDPRT'))
        portable.append(p)
    write_json(root/'portable_parts.json',portable)
    source=root/'source_code';source.mkdir(exist_ok=True)
    shutil.copytree(workspace/'spinefe',source/'spinefe',dirs_exist_ok=True,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    shutil.copy2(workspace/'config.local.json',source/'config.local.json')
    readme='''第7例：自动化建模跨病例检查包

先看 assembly_views.png（正面、侧面、后斜位）与 component_details.png（剖面、软骨、韧带附着）。
model_review.html 是自带脚本的离线三维网页；可旋转、缩放，通过上方按钮与右侧构件列表隐藏/显示。
也可双击 View_Model.cmd 使用已安装的CT环境打开本地VTK查看器；1为不透明骨骼，2为透明骨骼，左侧复选框切换组织。
assembly.glb 为可迁移的三维装配模型（米单位、已移到局部中心），assembly.vtm 及assembly子文件夹为原坐标VTK分组表面。
cad目录：8组终板/纤维环/髓核的SLDPRT、STEP；ligaments目录：22条韧带估计包络的SLDPRT、STEP。
surfaces与display目录包含本次实际生成的骨骼和构件STL；mesh目录为本例新生成的体网格。

本次以第7例现有CT及神经网络分割结果为明确输入，未重跑神经网络；骨面、解剖定位、CAD、韧带、软骨和网格均重新计算。
没有复制09例几何、附着点或节点号，也没有读取第7例以前生成的CAD/解剖种子。
这是建模模块测试，不是端到端分割泛化或力学可靠性验证；未启动ANSYS求解。

本次跨病例暴露并修复了两处通用问题：Gmsh椭圆长短轴顺序限制，以及软骨射线查询可能误取关节背面。
未为第7例手工修改坐标，也未放宽原有贴合阈值。失败和恢复记录保留在run.json，原日志保留在工作目录。

需要您重点检查：
1. 终板边缘：原生CAD与骨面距离P95约0.07–0.11 mm，局部最大约0.80 mm，不应把平均贴合好理解为所有边缘都贴合。
2. 髓核/纤维环大小和椎间盘外形：两者按共同腔体构建，实际STEP布尔交叠体积为0。
3. 韧带走向与宽度、关节软骨覆盖范围：均为解剖规则估计，未从本例影像测量出真实软组织。
4. CAD和体网格：软组织体网格根据同一拟合曲面另行生成，与原生CAD近似一致；两套贴合检查分别列出，不能混为同一几何误差。

quality_summary.json是摘要；surface_quality.json、endplate_fit.json、interface_surface_quality.json、attachment_quality.json是逐项结果。
网页自动交互检查受内置浏览器本地文件策略限制，未执行；实际模型渲染图片和几何数据已经检查。
source_code保留本次通用程序快照。复现入口为python -m spinefe.geometry_review，需使用原CT环境、SolidWorks及run.json中明确记录的输入。
'''
    (root/'检查说明.txt').write_text(readme,encoding='utf-8')
    included=[]
    for folder in ['surfaces','display','cad','ligaments','mesh','assembly','source_code']:
        included.extend(p for p in (root/folder).rglob('*') if p.is_file())
    included.extend(p for p in root.iterdir() if p.is_file() and p.suffix.lower() in ['.json','.png','.html','.glb','.vtm','.cmd','.py','.txt'])
    archive=root.with_suffix('.zip');require(not archive.exists(),'Existing delivery archive preserved')
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for p in included:z.write(p,p.relative_to(root))
    with zipfile.ZipFile(archive) as z:require(z.testzip() is None,'Archive checksum failed')
    write_json(root/'package_verification.json',{'zip':str(archive),'bytes':archive.stat().st_size,'entries':len(included),'crc_pass':True,'sha256':fingerprint(archive)})
    print('DELIVERED',archive,archive.stat().st_size,flush=True)

if __name__=='__main__':main()
