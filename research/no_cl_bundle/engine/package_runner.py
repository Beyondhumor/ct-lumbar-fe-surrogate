"""Relocatable L3-L5 DHI geometry and one-step ROM research application."""
from pathlib import Path
from datetime import datetime,timezone
import os,sys,json,argparse,hashlib,traceback,shutil,time,html,csv

ROOT=Path(__file__).resolve().parent.parent
os.environ['PATH']=os.pathsep.join(str(p) for p in [ROOT/'runtime',ROOT/'runtime/Library/bin',ROOT/'runtime/DLLs'])+os.pathsep+os.environ.get('PATH','')
_ACTIVE_OUT=None
_dll_handles=[]
for p in [ROOT/'runtime',ROOT/'runtime/Library/bin',ROOT/'runtime/DLLs']:
    if p.exists() and hasattr(os,'add_dll_directory'):_dll_handles.append(os.add_dll_directory(str(p)))
for key,folder in [('TEMP',ROOT/'cache/temp'),('TMP',ROOT/'cache/temp'),('MPLCONFIGDIR',ROOT/'cache/matplotlib')]:
    folder.mkdir(parents=True,exist_ok=True);os.environ[key]=str(folder)
sys.path.insert(0,str(ROOT/'modeling'))
import numpy as np
import psutil
import app
import analysis_engine as a
import strict_linear_trial as linear
import linear_condense_build as condense
import linear_rom_native_verify as native
import linear_unilateral_reduced as reduced
import kinematics_guard

def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def write(p,v):a.write(Path(p),v)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def esc(v):return html.escape(str(v),quote=True)
LABEL={'flexion':'前屈','extension':'后伸','left_bending':'左侧弯','right_bending':'右侧弯','standing':'站立'}

def render(out,result):
    rows=[];csvrows=[]
    for name,r in result.get('cases',{}).items():
        phase,direction=name.split('_',1);rom=r['ROM'];ref=r.get('healthy_reference_comparison',{})
        values=[]
        for disc in ['L3_L4','L4_L5']:
            v=rom[disc]['ROM_deg'];compare=ref.get(disc)
            values.append(f'{v:.3f}'+(f'<br><small>参考 {compare["target_deg"]:.2f}，偏差 {compare["relative_error"]:+.1%}</small>' if compare else ''))
            csvrows.append([name,disc,v,compare['target_deg'] if compare else '',compare['relative_error'] if compare else '',compare['within20percent'] if compare else '',r['elapsed_seconds']])
        status='范围内' if ref and all(v['within20percent'] for v in ref.values()) else '部分超出健康范围' if ref else '研究工况'
        if r.get('kinematic_applicability',{}).get('requires_finite_motion_verification'):
            status+='；小变形近似需校核'
        prefix='analysis/'+name+'/'+name
        rows.append(f'<tr><td>{"10 N·m" if phase=="rom" else "500 N / 7.5 N·m"}<br>{LABEL[direction]}</td><td>{values[0]}</td><td>{values[1]}</td><td>{esc(status)}</td><td>{r["elapsed_seconds"]:.2f}s</td><td><a href="{prefix}/linear_model.cdb">CDB</a> · <a href="{prefix}/linear_model.db">DB</a> · <a href="{prefix}/result.rst">RST</a> · <a href="{prefix}/查看结果.inp">查看脚本</a></td></tr>')
    status={'running':'正在计算','geometry_complete':'几何模型已生成，未进行有限元计算','completed':'计算与数值检查完成','failed':'未通过，请查看原因'}.get(result['status'],result['status'])
    css='body{font:16px system-ui,"Microsoft YaHei";line-height:1.7;max-width:1150px;margin:35px auto;padding:0 22px;background:#f3f7f9;color:#18374b}article{background:white;padding:24px;margin:18px 0;border-radius:12px}table{width:100%;border-collapse:collapse}td,th{padding:10px;border-bottom:1px solid #dae4e9;text-align:right}td:first-child,th:first-child{text-align:left}small{color:#566c7d}a{color:#166587}.note{border-left:5px solid #b57a25}'
    page='<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>L3–L5 DHI建模结果</title><style>'+css+'</style><h1>L3–L5 DHI自动建模与计算</h1><p>'+esc(status)+'</p>'
    page+='<article><p><a href="model/model_preview.html">打开真实三维模型</a> · <a href="model/model_preview.png">模型图片</a> · <a href="input.json">本次输入</a> · <a href="results.json">完整结果</a> · <a href="run.log">运行日志</a></p><p>DHI=(a+c)/(n+o)，按相对基准比例改变平均盘高，保留原骨形和楔形高度差。输入不代表新患者CT重建。</p><table><tr><th>节段</th><th>DHI</th><th>相对基准盘高</th></tr>'
    for disc,v in result['measurements'].items():
        dhi=app.geom.dhi(v);ratio=dhi/app.geom.dhi(app.geom.BASE_MEASURE[disc]);page+=f'<tr><td>{disc.replace("_","–")}</td><td>{dhi:.6f}</td><td>{ratio:.3f}</td></tr>'
    page+='</table></article>'
    if rows:page+='<article><h2>转角结果（°，相对本次中立位）</h2><table><tr><th>工况</th><th>L3–L4</th><th>L4–L5</th><th>参考对照</th><th>原生求解</th><th>ANSYS文件</th></tr>'+''.join(rows)+'</table><p>10 N·m健康参考数据来自<a href="https://pubmed.ncbi.nlm.nih.gov/2603060/">Yamamoto等1989</a>。500 N＋7.5 N·m不使用该参考作验收；站立工况只有500 N。健康范围超出不触发重新拟合。</p></article>'
    if result.get('error'):page+='<article class="note"><h2>本次未通过原因</h2><p>'+esc(result['error'])+'</p></article>'
    screened=[name for name,r in result.get('cases',{}).items() if 'kinematic_applicability' in r]
    flagged=[name for name in screened if result['cases'][name]['kinematic_applicability']['requires_finite_motion_verification']]
    if screened:
        page+='<article class="note"><h2>力学适用性检查</h2><p>已检查 '+str(len(screened))+' 个工况，其中 '+str(len(flagged))+' 个需要进一步核对有限转动和体积变化。数值求解完成不代表小变形近似已经有效，也不代表患者力学已经验证。</p>'
        for name in screened:
            page+='<p>'+esc(name)+'：<a href="analysis/'+name+'/'+name+'/kinematic_applicability.json">查看应变与位移推算的体积变化</a></p>'
        page+='<p>提示阈值用于工程筛查，不是临床异常标准；程序保留计算结果，不自动调整材料或荷载。</p></article>'
    page+='<article class="note"><h2>模型范围</h2><p>材料线弹性、小变形；连接整体分段线性。先在小规模等效模型中迭代计算只受拉韧带及带实际间隙的关节受压状态，再固定该工况状态，ANSYS一次完整加载。前处理另含12个独立单位荷载和2个重构对照工况，整套耗时长于单个方向的求解时间。</p><p>材料与校准参数固定，不随输入DHI重新拟合。基准ROM曾用于校准，尚非独立临床验证。椎骨为刚体、未启用真实骨性硬限位；局部应变可能较大，组织应力暂不能直接作为临床或退变规律结论。</p><p>“仅生成几何”提供STL、盘体网格VTU和预览。最终CDB、DB、RST由计算模式按工况生成；model/FE是内部载体输入，不是最终校准模型。CDB导入Workbench不保证生成完整可编辑的Mechanical连接树。</p></article></html>'
    (out/'report.html').write_text(page,encoding='utf-8')
    with (out/'ROM_results.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f);w.writerow(['case','disc','ROM_deg','healthy_reference_deg','relative_error','within20percent','native_seconds']);w.writerows(csvrows)
    write(out/'results.json',result)

def cleanup_native(case):
    # Only owned solver scratch generated by this run; retain all review files.
    case=Path(case).resolve()
    for name in ['result.esav','result.osav','result.emat','result.full','result.DSP','result.rdb','condense.esav','condense.emat','condense.full','condense.DSP','condense.rst']:
        p=case/name
        if p.exists():
            assert p.resolve().is_relative_to(case);p.unlink()

def run(config,mode):
    global _ACTIVE_OUT
    if not str(ROOT).isascii():raise ValueError('请把程序放在英文路径，例如D:/SpineDHI_ROM_Tool，再运行ANSYS。')
    values=read(config);measure=values.get('measurements',values)
    if set(measure)!={'L3_L4','L4_L5'}:raise ValueError('需要L3_L4和L4_L5两个节段的a、c、n、o。')
    for v in measure.values():app.geom.dhi(v)
    settings=read(ROOT/'settings.json');exe=Path(settings['ansys_executable'])
    if mode!='model' and not exe.is_file():raise ValueError('未找到ANSYS，请在界面设置正确的ANSYS.exe路径。')
    cores=int(settings.get('cores',4))
    if not 1<=cores<=16:raise ValueError('求解核心数应在1–16之间。')
    linear.EXE=exe;linear.CORES=cores;condense.EXE=exe;condense.CORES=cores;a.fe.previous.EXE=exe
    params_file=ROOT/'reference/calibrated_parameters.json';params=read(params_file);frozen=sha(params_file)
    out=ROOT/'results'/datetime.now().strftime('%Y%m%d_%H%M%S_%f');out.mkdir(parents=True)
    _ACTIVE_OUT=out
    print('OUTPUT='+str(out),flush=True)
    result={'status':'running','mode':mode,'measurements':measure,'parameters':params,'frozen_parameter_sha256':frozen,
      'parameter_refitting_performed':False,'bone_collision_enforced':False,'independent_clinical_validation':False,'cases':{},'started_utc':datetime.now(timezone.utc).isoformat()}
    write(out/'input.json',{'measurements':measure});write(out/'frozen_parameters.json',params);render(out,result)
    try:
        cfg={'measurements':measure,'compression_method':'vertical_dead_load','equilibrate_neutral':False,'L45_reference_stiffness_scale':1.,'reference_L45_offset_mm':0.,
          'bone_contact_penalty_n_per_mm3':3000.,'bone_two_sided_contacts':True,'bone_contact_proxy_cleanup':True,'bone_external_rigid_targets':False,
          'bone_contact_algorithm':'augmented_lagrange','bone_contact_detection':'surface_projection','bone_contact_pinball_mm':.75,'bone_contact_slave_refinement_mm':0.,'ansys_executable':str(exe)}
        print('[建模] 生成双节段几何、实际关节间隙与网格',flush=True)
        src=app.prepare(cfg,'validation',['extension'],24,'model',output_dir=out/'model')
        print('SOURCE='+str(src),flush=True)
        import pickle
        m=pickle.load((src/'research_model.pkl').open('rb'))
        result['DHI_mapping']=m['geometry_report']['DHI_inputs'];result['initial_mesh_quality']=a.fe.quadratic.jacobian_check(m,np.zeros_like(m['points']))
        if not result['initial_mesh_quality']['passed']:raise ValueError('初始实体网格检查未通过。')
        if mode=='model':result['status']='geometry_complete';render(out,result);return 0
        internal=out/'internal';internal.mkdir();base=internal/'linear_base'
        info=linear.prepare(src,base)
        if not all(abs(l['young_mpa']-80)<1e-12 for l in m['links'] if l['type']=='ALL'):raise ValueError('基准ALL先验与冻结参数不一致。')
        print('[前处理] 两个独立重构对照',flush=True)
        for name in ['pure_extension','pure_left']:linear.solve(base,name,info);cleanup_native(base/name)
        cond=internal/'condensed';print('[前处理] 12个独立单位荷载提取等效刚度',flush=True)
        if not condense.build(base,cond,180)['passed']:raise ValueError('等效刚度核验未通过。')
        cleanup_native(cond);native.BASE=base;native.CONDENSED=cond;model=reduced.ReducedModel(cond)
        x=np.load(base/'points.npy');ids=np.array(info['force_nodes_zero_based']);forces=np.array(info['force_vectors_n']);p=x[info['pilots']['L3']]
        compression=np.r_[forces.sum(0),np.cross(x[ids]-p,forces).sum(0),np.zeros(6)]
        jobs=[]
        if mode in ['rom','both']:jobs += [('rom',d) for d in reduced.DIRECTIONS]
        if mode in ['study','both']:jobs += [('study',d) for d in ['standing',*reduced.DIRECTIONS]]
        for phase,d in jobs:
            name=phase+'_'+d;direction='extension' if d=='standing' else d
            if phase=='rom':rec=model.solve(params,direction);moment=model.load(direction);load={'compression_n':0,'moment_nmm':moment[3:6].tolist()}
            else:
                moment=np.zeros(12) if d=='standing' else model.load(direction,7.5)
                rec=model.solve(params,direction,moment_nm=0 if d=='standing' else 7.5,force=compression+moment);load={'compression_n':500,'moment_nmm':moment[3:6].tolist()}
            print('[计算] '+('ROM纯10 N·m ' if phase=='rom' else '研究500 N / 7.5 N·m ')+LABEL[d],flush=True)
            r=native.verify(out/'analysis'/name,name,params,rec,load)
            case=out/'analysis'/name/name;u=np.genfromtxt(case/'displacement.csv',delimiter=',')[:len(m['points']),:3]
            r['deformed_mesh_quality']=a.fe.quadratic.jacobian_check(m,u)
            if not r['deformed_mesh_quality']['passed']:raise ValueError(name+'变形后网格检查未通过。')
            r['kinematic_applicability']=kinematics_guard.assess(m,u)
            write(case/'kinematic_applicability.json',r['kinematic_applicability'])
            r['mechanical_validation_status']='requires_finite_motion_check' if r['kinematic_applicability']['requires_finite_motion_verification'] else 'not_independently_validated'
            if phase=='rom':r['healthy_reference_comparison']={disc:{'target_deg':reduced.TARGET[disc][d],'relative_error':r['ROM'][disc]['ROM_deg']/reduced.TARGET[disc][d]-1,'within20percent':abs(r['ROM'][disc]['ROM_deg']/reduced.TARGET[disc][d]-1)<=.2} for disc in reduced.TARGET}
            r['material_E_nu_fixed_from_reference']=True;result['cases'][name]=r
            (case/'查看结果.inp').write_text('/CLEAR,START\nRESUME,linear_model,db\n/POST1\nFILE,result,rst\nSET,LAST\nALLSEL,ALL\nPLNSOL,U,SUM\n',encoding='ascii')
            write(out/'analysis'/name/'verified_result.json',r);cleanup_native(case);render(out,result)
        assert sha(params_file)==frozen
        result.update(status='completed',all_numerical_checks_passed=True,finished_utc=datetime.now(timezone.utc).isoformat())
        result['kinematic_screen_completed']=True
        result['requires_finite_motion_check_cases']=[name for name,r in result['cases'].items() if r['kinematic_applicability']['requires_finite_motion_verification']]
        result['kinematic_screen_is_clinical_validation']=False
        result['healthy_ROM_points_in20percent']=sum(v['within20percent'] for r in result['cases'].values() for v in r.get('healthy_reference_comparison',{}).values())
        result['healthy_ROM_points_total']=sum(len(r.get('healthy_reference_comparison',{})) for r in result['cases'].values())
        render(out,result);print('完成：'+str(out/'report.html'),flush=True);return 0
    except Exception as exc:
        result.update(status='failed',error=str(exc),finished_utc=datetime.now(timezone.utc).isoformat())
        (out/'failure_trace.txt').write_text(traceback.format_exc(),encoding='utf-8');render(out,result);raise

def main():
    p=argparse.ArgumentParser();p.add_argument('--config',type=Path,required=True);p.add_argument('--mode',choices=['model','rom','study','both'],default='rom');args=p.parse_args()
    lock=ROOT/'cache/runner.lock';owner={'pid':os.getpid(),'started_utc':datetime.now(timezone.utc).isoformat()}
    if lock.exists():
        prior=read(lock)
        if psutil.pid_exists(prior['pid']):raise RuntimeError('已有本程序任务运行，请等待其结束。')
        lock.unlink()
    fd=os.open(str(lock),os.O_CREAT|os.O_EXCL|os.O_WRONLY);os.write(fd,json.dumps(owner).encode());os.close(fd)
    try:
        # CLI and GUI both save a complete UTF-8 log under the package.
        log=ROOT/'logs'/('worker_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f')+'.log')
        class Tee:
            def __init__(self,original,file):self.original=original;self.file=file
            def write(self,s):self.original.write(s);self.file.write(s);self.file.flush()
            def flush(self):self.original.flush();self.file.flush()
        with log.open('w',encoding='utf-8') as f:
            original=sys.stdout;sys.stdout=Tee(original,f)
            try:code=run(args.config,args.mode)
            finally:sys.stdout=original
        # Root report log link is local, even when folder is moved later.
        candidates=sorted((ROOT/'results').iterdir(),key=lambda q:q.name)
        if candidates:shutil.copy2(log,candidates[-1]/'run.log')
        return code
    finally:
        if _ACTIVE_OUT is not None and 'log' in locals() and log.exists():shutil.copy2(log,_ACTIVE_OUT/'run.log')
        if lock.exists() and read(lock).get('pid')==os.getpid():lock.unlink()

if __name__=='__main__':
    try:raise SystemExit(main())
    except Exception:traceback.print_exc();raise SystemExit(2)
