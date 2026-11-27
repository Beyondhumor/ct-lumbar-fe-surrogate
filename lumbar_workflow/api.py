"""Portable entry points over the archived research algorithms."""
from pathlib import Path
import argparse,json,os,sys
import numpy as np
ROOT=Path(__file__).resolve().parents[1]

def backend():
    sys.path.insert(0,str(ROOT/'research'))
    import parameterized as pb
    # Runtime writes belong in a user-selected directory, never in input models.
    work=Path(os.environ.get('LUMBAR_WORK_DIR',str(Path.cwd()/'work'))).resolve()
    work.mkdir(parents=True,exist_ok=True);(work/'scratch').mkdir(exist_ok=True)
    pb.study.no_cl.ROOT=work
    from .regional import add_regional_outputs
    if not hasattr(pb.fe,'output_rows_original'):
        pb.fe.output_rows_original=pb.fe.output_rows
        pb.fe.output_rows=lambda *args:add_regional_outputs(pb,*args)
    return pb

def solve_model(folder,values):
    from .model_io import load_model
    pb=backend();m=load_model(folder)
    if not pb.study.quad.jacobian_check(m,np.zeros_like(m['points']))['passed']:
        raise ValueError('Reference Jacobian gate failed')
    out=pb.fe.fe(values,m)
    for level in pb.fe.DISCS:
        for metric in ('af_posterior_mean_vm_mpa','af_posterior_p95_vm_mpa'):
            out[f'{level}/study_summary/{metric}']=max(out[f'{level}/study_{d}/{metric}'] for d in pb.fe.MOMENTS)
    return out

def encode(profile,values):
    vector=[]
    for level in ('L3_L4','L4_L5'):
        for key in ('center_xy_mm','radii_xy_mm','bottom_z_mm','top_z_mm'):
            vector.extend(profile['discs'][level][key])
    for name in sorted(profile['facets']):
        f=profile['facets'][name]
        vector.extend(f['center_mm']);vector.extend(f['normal']);vector.extend((f['area_mm2'],f['gap_mm']))
    vector.extend(profile['load_center_mm'])
    vector.extend(values[k] for k in ('AF_E34_mpa','AF_E45_mpa','NP_E34_mpa','NP_E45_mpa'))
    result=np.asarray(vector,float)
    if result.shape!=(67,) or not np.isfinite(result).all():raise ValueError('Expected 63 landmarks and 4 moduli')
    return result

def prepare_ct(args):
    # Use the full imaging package, not the reduced FE support namespace.
    from spinefe.imaging import load_ct,extract
    from spinefe.anatomy import infer,validate
    from spinefe.components import fit_disc_surfaces
    import subprocess
    out=Path(args.output);out.mkdir(parents=True,exist_ok=False)
    cfg=json.loads(Path(args.config).read_text(encoding='utf8'))
    (out/'images').mkdir();(out/'surfaces').mkdir()
    ct,meta=load_ct(args.input,out/'images',args.series_uid)
    if args.segmentation:seg=Path(args.segmentation)
    else:
        subprocess.run([sys.executable,'-m','spinefe.inference','--ct',str(ct),'--out',str(out/'images'),'--levels',*cfg['levels'],'--device',args.device],check=True)
        seg=out/'images/segmentation.nii.gz'
    bones=extract(seg,ct,cfg['levels'],out/'surfaces',cfg['surface'])
    anatomy=fit_disc_surfaces(infer(bones,cfg['anatomy']),bones)
    validate(anatomy,cfg['levels'])
    (out/'anatomy.json').write_text(json.dumps(anatomy,indent=2,allow_nan=False),encoding='utf8')
    (out/'imaging_provenance_PRIVATE.json').write_text(json.dumps(meta,indent=2,default=str),encoding='utf8')
    print('Prepared CT surfaces and fitted tissue fields. Review anatomy before building the research model.')

def main():
    parser=argparse.ArgumentParser(description='CT, parametric T10 FE and surrogate research workflow')
    commands=parser.add_subparsers(dest='command',required=True)
    p=commands.add_parser('solve');p.add_argument('--model',required=True);p.add_argument('--inputs',required=True);p.add_argument('--output',required=True)
    p=commands.add_parser('build');p.add_argument('--atlas',required=True);p.add_argument('--landmarks',required=True);p.add_argument('--output',required=True)
    p=commands.add_parser('prepare-ct');p.add_argument('--input',required=True);p.add_argument('--output',required=True);p.add_argument('--config',default=str(ROOT/'config/imaging.json'));p.add_argument('--series-uid');p.add_argument('--segmentation');p.add_argument('--device',choices=['cpu','gpu'],default='cpu')
    p=commands.add_parser('train-parent');p.add_argument('--dataset',required=True,help='Directory containing design.json and labels/');p.add_argument('--output',required=True)
    p=commands.add_parser('predict-parent');p.add_argument('--weights',required=True);p.add_argument('--inputs',required=True);p.add_argument('--output',required=True)
    p=commands.add_parser('batch-parent');p.add_argument('--atlas',required=True);p.add_argument('--output',required=True);p.add_argument('--limit',type=int)
    p=commands.add_parser('train-landmark');p.add_argument('--labels',required=True);p.add_argument('--output',required=True)
    p=commands.add_parser('demo');p.add_argument('--output',default='demo_run')
    args=parser.parse_args()
    if args.command=='batch-parent':
        from .surrogate import generate_parent
        return generate_parent(args.atlas,args.output,args.limit)
    if args.command=='train-landmark':
        from .surrogate import ridge_lopo
        return ridge_lopo(args.labels,args.output)
    if args.command=='prepare-ct':return prepare_ct(args)
    if args.command=='demo':
        from .synthetic import run
        return run(Path(args.output))
    if args.command=='solve':
        values=json.loads(Path(args.inputs).read_text(encoding='utf8'));values=values.get('inputs',values)
        out=solve_model(args.model,values)
        Path(args.output).write_text(json.dumps(out,indent=2,allow_nan=False),encoding='utf8')
    elif args.command=='build':
        from .model_io import load_model,save_model,export_mesh
        pb=backend();profile=json.loads(Path(args.landmarks).read_text(encoding='utf8'))
        m=pb.make_model(profile,load_model(args.atlas));save_model(m,args.output);export_mesh(m,Path(args.output)/'mesh.vtu')
    elif args.command=='train-parent':
        import shutil
        backend();import train
        out=Path(args.output);out.mkdir(parents=True,exist_ok=False)
        shutil.copy2(Path(args.dataset)/'design.json',out/'design.json');shutil.copytree(Path(args.dataset)/'labels',out/'labels')
        train.ROOT=out;train.fe.HERE=out;train.train()
    elif args.command=='predict-parent':
        import joblib
        backend();import train
        # joblib/pickle weights must come from a trusted source.
        bundle=joblib.load(args.weights);out=train.predict(bundle,json.loads(Path(args.inputs).read_text(encoding='utf8')))
        Path(args.output).write_text(json.dumps(out,indent=2,allow_nan=False),encoding='utf8')

if __name__=='__main__':main()
