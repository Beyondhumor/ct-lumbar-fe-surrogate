"""Standalone entry point for DHI reference modeling and ANSYS analysis."""
from pathlib import Path
from datetime import datetime
import argparse,json,pickle,sys,traceback,shutil,subprocess,re
import numpy as np
import geometry_model as geom
import analysis_engine as analysis

ROOT=Path(__file__).resolve().parent.parent
def prepare(config,mode='study',directions=None,theta=24,name=None,output_dir=None):
    if name is not None and (not re.fullmatch(r'[A-Za-z][A-Za-z0-9_]{0,79}',name) or name.upper() in ['CON','PRN','AUX','NUL']):raise ValueError('Task name must be a short ASCII identifier, without path separators')
    measurements=config.get('measurements',config)
    if theta not in (24,36,48):raise ValueError('theta must be 24,36,48')
    print('[1/4] DHI参数、双节段几何和连接同步更新',flush=True)
    settings=analysis.read(ROOT/'assets/model_settings.json') if (ROOT/'assets/model_settings.json').exists() else {}
    pose_offset=config.get('reference_L45_offset_mm',settings.get('reference_L45_offset_mm',0.))
    model=geom.build(ROOT,measurements,theta,pose_offset)
    from geometry_review import review,export_geometry
    report=review(ROOT,model)
    if not report['passed']:raise ValueError('Geometry rejected: '+json.dumps(report,ensure_ascii=False))
    scale=config.get('L45_reference_stiffness_scale',settings.get('L45_reference_stiffness_scale',1.))
    model=geom.calibrate_level(model,scale)
    from bone_stops import install as install_stops
    two_sided=config.get('bone_two_sided_contacts',settings.get('bone_two_sided_contacts',False))
    if not isinstance(two_sided,bool):raise ValueError('bone_two_sided_contacts must be boolean')
    proxy_cleanup=config.get('bone_contact_proxy_cleanup',settings.get('bone_contact_proxy_cleanup',False))
    if not isinstance(proxy_cleanup,bool):raise ValueError('bone_contact_proxy_cleanup must be boolean')
    split_normals=config.get('bone_split_feature_normals',settings.get('bone_split_feature_normals',False))
    if not isinstance(split_normals,bool):raise ValueError('bone_split_feature_normals must be boolean')
    external=config.get('bone_external_rigid_targets',settings.get('bone_external_rigid_targets',False))
    if not isinstance(external,bool):raise ValueError('bone_external_rigid_targets must be boolean')
    bone_kn=float(config.get('bone_contact_penalty_n_per_mm3',settings.get('bone_contact_penalty_n_per_mm3',300.)))
    if not np.isfinite(bone_kn) or bone_kn<=0:raise ValueError('Bone contact numerical penalty must be positive and finite')
    bone_algorithm=config.get('bone_contact_algorithm',settings.get('bone_contact_algorithm','augmented_lagrange'))
    refinement=float(config.get('bone_contact_slave_refinement_mm',settings.get('bone_contact_slave_refinement_mm',0.)))
    if not np.isfinite(refinement) or not 0<=refinement<=3:raise ValueError('Contact refinement threshold must be0..3mm')
    model=install_stops(ROOT,model,kn=bone_kn,external_targets=external,two_sided=two_sided,proxy_cleanup=proxy_cleanup,split_normals=split_normals,algorithm=bone_algorithm,slave_refinement_mm=refinement)
    unified=config.get('bone_unified_detection',settings.get('bone_unified_detection',False))
    if not isinstance(unified,bool):raise ValueError('bone_unified_detection must be boolean')
    if unified:
        for c in model['contacts']:
            if c['name'].endswith('_posterior_bone_stop'):
                c.update(detection_method='gauss',target_normal_nodal_detection=False,unified_contact_detection=True)
    detection=config.get('bone_contact_detection',settings.get('bone_contact_detection','inherited'))
    if detection not in ('inherited','surface_projection'):raise ValueError('Unknown bone contact detection override')
    if unified and detection!='inherited':raise ValueError('Conflicting bone contact detection options')
    if detection=='surface_projection':
        for c in model['contacts']:
            if c['name'].endswith('_posterior_bone_stop'):
                c.update(detection_method='surface_projection',target_normal_nodal_detection=False,unified_contact_detection=False)
    bone_pinball=float(config.get('bone_contact_pinball_mm',settings.get('bone_contact_pinball_mm',3.)))
    if not np.isfinite(bone_pinball) or not .05<=bone_pinball<=5.:raise ValueError('Bone contact search radius must be between0.05 and5mm')
    for c in model['contacts']:
        if c['name'].endswith('_posterior_bone_stop'):c['pinball_mm']=bone_pinball
    compression=config.get('compression_method',settings.get('compression_method','vertical_dead_load'))
    if compression not in ('vertical_dead_load','disc_center_follower'):raise ValueError('Unknown compression method')
    if compression=='disc_center_follower' and mode=='study':
        from follower_loading import install as install_loads
        model=install_loads(model)
    model=analysis.fe.quadratic.elevate(model)
    model['geometry_report']['quadratic_diagnostic']['pressure_formulation']='SOLID187 KEYOPT6=2 internal linear pressure for NP/AF; KEYOPT6=0 pure displacement EP'
    out=Path(output_dir) if output_dir is not None else ROOT/'results'/(name or datetime.now().strftime('DHI_%Y%m%d_%H%M%S_%f'));out.mkdir(exist_ok=False,parents=True)
    analysis.write(out/'configuration.json',{'measurements':measurements,'mode':mode,'theta':theta,'L45_reference_stiffness_scale':scale})
    analysis.write(out/'geometry_review.json',report);analysis.write(out/'geometry_report.json',model['geometry_report'])
    print('[2/4] 输出模型预览及ANSYS输入文件',flush=True)
    export_geometry(ROOT,model,out)
    from dhi_preview import render as preview
    preview(out,model)
    p=analysis.protocol(ROOT,model,mode,directions)
    equilibrium=config.get('equilibrate_neutral',settings.get('solve_neutral_equilibrium',False))
    if not isinstance(equilibrium,bool):raise ValueError('equilibrate_neutral must be boolean')
    p['solve_neutral_equilibrium']=equilibrium
    p['bone_contact_numerical_penalty_n_per_mm3']=bone_kn
    p['bone_two_sided_contacts']=two_sided
    p['bone_contact_proxy_cleanup']=proxy_cleanup
    p['bone_split_feature_normals']=split_normals
    p['bone_contact_algorithm']=bone_algorithm
    p['bone_unified_detection']=unified
    p['bone_contact_detection']=detection
    p['bone_contact_pinball_mm']=bone_pinball
    p['bone_contact_slave_refinement_mm']=refinement
    reference_name=settings.get('study_reference_run')
    if reference_name is not None and not re.fullmatch(r'[A-Za-z][A-Za-z0-9_]{0,79}',reference_name):raise ValueError('Invalid configured study reference run')
    p['comparison_reference_run']=reference_name
    if model.get('follower_actuators'):
        if equilibrium:raise ValueError('Follower actuator ramp must start in the first load step; equilibrate_neutral must be false')
        p['compression_method']='disc_center_follower'
        p['load_method']='disc_center_follower_connectors'
        p['compression_scope']='constant-tension endplate-centre connectors; external loading devices, not anatomical springs; not an optimized patient-specific follower path'
    p['ansys_executable']=config.get('ansys_executable',settings.get('ansys_executable',str(analysis.fe.previous.EXE)))
    options=config.get('solver_options',{})
    if set(options)-{'unsymmetric_comparison','minimum_substeps','force_convergence_relative','timeout_seconds'}:raise ValueError('Unknown solver option')
    if 'timeout_seconds' in options and not 120<=float(options['timeout_seconds'])<=14400:raise ValueError('Solver timeout must be between120 and14400 seconds')
    p['solver_controls'].update(options)
    analysis.write(out/'configuration.json',{'measurements':measurements,'mode':mode,'theta':theta,'L45_reference_stiffness_scale':scale,'reference_L45_offset_mm':pose_offset,'solver_options':options,'bone_external_rigid_targets':external,'equilibrate_neutral':equilibrium,'compression_method':compression,'bone_contact_penalty_n_per_mm3':bone_kn,'bone_two_sided_contacts':two_sided,'bone_contact_proxy_cleanup':proxy_cleanup,'bone_unified_detection':unified,'bone_split_feature_normals':split_normals,'bone_contact_algorithm':bone_algorithm,'bone_contact_detection':detection,'bone_contact_pinball_mm':bone_pinball,'bone_contact_slave_refinement_mm':refinement})
    analysis.export(model,p,out/'FE');analysis.write(out/'protocol.json',p)
    review_text='''ANSYS人工复核

本文件夹是原生MAPDL有限元模型及求解文件，连接已直接写入单元、约束和接触对。
它不是带完整Mechanical树的Workbench工程。仅导入STL/STEP不会包含这些连接。

每个cases/工况内：
  model.inp：完整中立有限元模型、材料、刚体约束、只拉韧带、接触和命名组件。
  solve.inp：读取model.inp，从零外载状态开始，顺序加载并输出原生结果。
  neutral_model.cdb：求解启动后导出的中立模型档案，含网格、材料、连接、支承和组件，不含后续外载命令。
  initial.db / result.rst：求解前数据库和原生结果，成功后可在MAPDL查看。
  case_manifest.json：实际荷载、源文件SHA256、加载阶段和力分配。

将MAPDL工作目录设为相应cases/工况后，检查中立模型：
  /CLEAR,START
  /PREP7
  CDREAD,DB,neutral_model,cdb
  ALLSEL,ALL
  CMLIST
  ETLIST
  RLIST
  DLIST
  CNCHECK,DETAIL
  EPLOT

同一目录查看已有结果（先确认该工况原生完成且报告quality_passed为true）：
  /CLEAR,START
  RESUME,initial,db
  /POST1
  FILE,result,rst
  SET,LAST
  PLNSOL,U,SUM
  PLESOL,S,EQV

主要命名组件：LOAD_L3_TOP（真实加载面节点）、L3/L4/L5_PILOT、
L3/L4/L5_RIGID_MEMBERS、L3L4/L4L5_AF/NP/EP、各韧带名称、C01起各接触对的SLAVE/MASTER。
具体接触类型和单元号见model_manifest.json。

椎骨采用刚体，原生模型显示的是用于连接、支承和接触的有限元载体表面。
完整原分割骨外形在../geometry/L3.stl、L4.stl、L5.stl及模型三维预览中。
骨接触罚刚度是数值约束参数，骨接触压力和辅助载体壳应力不能当作骨组织应力。
'''
    if model.get('follower_actuators'):
        review_text+='\n本运行加载方式覆盖上述通用说明：采用椎间盘上下端板中心的刚性耦合点及500N恒张力加载器，不在L3上端面施加竖直节点力。加载器是外部加载设备，K=0，不属于韧带或人体组织。其IFORCE=500随首载荷阶段从零加载；CDB中包含该加载定义，不能把它当作无加载定义的模型。此为端板中心连接随动近似，未优化个体化随动路径。逐工况follower_actuator_state.csv保存实际力与长度变化。\n'
    if proxy_cleanup:
        review_text+='\n骨接触覆盖上述通用初始穿透说明：本运行KEYOPT9=0，先把仅有初始微相交的FE从面代理节点投影到原始主骨面，位移不得超过0.075mm；完整CT骨形及主目标骨面不改，初始开放节点不动。具体节点前后坐标保存在geometry_report.json的bone_contact_proxy_cleanup。最终仍按原始完整骨面检查0.075mm容差，不以已调整代理面代替原骨检查。\n'
    (out/'FE/README_ANSYS.txt').write_text(review_text,encoding='utf8')
    analysis.write(out/'FE/named_connections.json',{
        'scope':'native FE entities and selections; not a Mechanical tree',
        'links':[{'name':r['name'],'type':r['type'],'nodes_zero_based':r['nodes'],'host_policy':'endpoints belong to the corresponding rigid vertebra',
                  'law':r.get('solver_law','LINK180 linear elastic positive-tension branch')} for r in model['links']],
        'contacts':[{'name':r['name'],'law':r.get('normal_response','linear cartilage foundation'),
                     'algorithm':r.get('contact_algorithm'),'detection':r.get('detection_method'),
                     'component_slave':'C%02d_SLAVE'%(i+1),'component_master':'C%02d_MASTER'%(i+1)} for i,r in enumerate(model['contacts'])],
        'permanent_disc_bone_attachment':'conforming disc endplate boundary nodes follow corresponding rigid bone through MPC184; no contact opening at these attachments',
        'loading':'500N constant-tension endplate-centre load actuators; L3 top-face nodal force zero; pure moment on existing L3_PILOT' if model.get('follower_actuators') else '500N on LOAD_L3_TOP via tributary area; pure moment on existing L3_PILOT',
        'external_load_actuators':model.get('follower_actuators',[]),
        'fixed':'L5 rigid body all six pilot DOFs constrained'})
    with (out/'research_model.pkl').open('wb') as f:pickle.dump(model,f,protocol=5)
    code=out/'executed_source';shutil.copytree(ROOT/'modeling',code,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    analysis.write(out/'provenance.json',{'asset_hashes':{f.name:analysis.fe.sha(f) for f in (ROOT/'assets').iterdir() if f.is_file()},
        'source_sha256':{f.relative_to(code).as_posix():analysis.fe.sha(f) for f in code.rglob('*.py')},
        'clinical_validation_complete':False,'original_program_modified':False})
    return out

if __name__=="__main__":
    raise SystemExit("请使用程序根目录的启动入口。")
