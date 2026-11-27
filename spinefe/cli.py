import argparse
import json
import sys
import subprocess
import importlib.metadata
import traceback
from datetime import datetime
from pathlib import Path
from .common import write_json,fingerprint,require


def run(args):
    cfg=json.loads(Path(args.config).read_text(encoding='utf-8-sig'))
    out=Path(args.output).resolve()
    require(not out.exists(),'Output already exists. Choose a new directory; implicit cache reuse is disabled.')
    out.mkdir(parents=True)
    manifest={'status':'running','started_local':datetime.now().isoformat(),'config':cfg,'software_version':'0.1.0','research_ready':False,'stages':{}}
    manifest['limitations']=['Inferred soft-tissue geometry and ligament anchors need anatomical review','Linear isotropic material baseline; no validated DHI material mapping','No facet sliding contact or annulus collagen reinforcement in current baseline','Voxel approximation of CAD surfaces; mesh convergence is required','Moment loading does not prescribe the posture angles in the proposal','No clinical prediction or validated rupture threshold']
    manifest['packages']={}
    for name in ['numpy','scipy','nibabel','trimesh','scikit-image','SimpleITK','pydicom','TotalSegmentator','torch','gmsh','pyvista','pywin32']:
        try:manifest['packages'][name]=importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:manifest['packages'][name]='missing'
    write_json(out/'run.json',manifest)
    try:
        from .imaging import load_ct,segment,extract
        from .anatomy import infer,validate
        from .solidworks import SolidWorks
        from .meshing import build
        from .ansys import export,solve
        for folder in ['images','surfaces','cad','mesh','ansys']:(out/folder).mkdir()
        print('[1/6] Reading CT',flush=True)
        ct,meta=load_ct(args.input,out/'images',args.series_uid)
        manifest['input']=meta
        if args.segmentation:
            seg=Path(args.segmentation).resolve()
            manifest['segmentation']={'mode':'explicit_existing_input','path':str(seg),'sha256':fingerprint(seg)}
        else:
            print('[2/6] Neural network inference in isolated process',flush=True)
            subprocess.run([sys.executable,'-m','spinefe.inference','--ct',str(ct),'--out',str(out/'images'),'--levels',*cfg['levels'],'--device',args.device],check=True)
            seg=out/'images'/'segmentation.nii.gz'
            manifest['segmentation']={'mode':'new_neural_network_inference','sha256':fingerprint(seg)}
        write_json(out/'run.json',manifest)
        print('[3/6] Surface reconstruction and smoothing',flush=True)
        bones=extract(seg,ct,cfg['levels'],out/'surfaces',cfg.get('surface',{}))
        write_json(out/'surfaces'/'quality.json',{k:v['report'] for k,v in bones.items()})
        manifest['stages']['surfaces']='passed';write_json(out/'run.json',manifest)
        if args.anatomy_json:
            anatomy=json.loads(Path(args.anatomy_json).read_text(encoding='utf-8-sig'))
            manifest['anatomy_override']={'path':str(Path(args.anatomy_json).resolve()),'sha256':fingerprint(args.anatomy_json)}
        else:
            anatomy=infer(bones,cfg.get('anatomy',{}))
            if cfg.get('anatomy',{}).get('fit_smoothed_surfaces',False):
                from .components import fit_disc_surfaces
                anatomy=fit_disc_surfaces(anatomy,bones)
        validate(anatomy,cfg['levels']);write_json(out/'anatomy.json',anatomy)
        print('[4/6] SolidWorks tissue construction',flush=True)
        sw=SolidWorks(cfg['solidworks']);tissues=sw.tissues(anatomy,out/'cad')
        if all('bottom_surface' in d for d in anatomy['discs']):
            from .components import ligament_geometry
            bundles=sw.ligament_solids(ligament_geometry(anatomy,bones),out/'cad')
            write_json(out/'cad'/'ligament_solids.json',bundles)
        write_json(out/'cad'/'solids.json',tissues);manifest['stages']['solidworks']='passed';write_json(out/'run.json',manifest)
        print('[5/6] Conformal finite element mesh',flush=True)
        mesh=build(bones,anatomy,tissues,out/'mesh',cfg['mesh'])
        sw.ligament_paths(mesh,out/'cad')
        write_json(out/'mesh'/'quality.json',mesh['report']);write_json(out/'mesh'/'ligaments.json',mesh['ligaments'])
        manifest['stages']['mesh']='passed';write_json(out/'run.json',manifest)
        export(mesh,cfg,out/'ansys');manifest['stages']['ansys_export']='passed'
        if args.solve:
            print('[6/6] ANSYS solve and verification (see recorded analysis_type)',flush=True)
            summary=solve(mesh,cfg,out/'ansys',args.timeout);manifest['stages']['solve']='passed'
        manifest['status']='completed';manifest['completed_local']=datetime.now().isoformat()
        write_json(out/'run.json',manifest)
        print('Completed:',out,flush=True)
    except BaseException as e:
        manifest['status']='failed';manifest['error']=str(e);write_json(out/'run.json',manifest)
        (out/'failure.txt').write_text(traceback.format_exc(),encoding='utf-8')
        raise


def main():
    parser=argparse.ArgumentParser(description='Local CT -> neural segmentation -> SolidWorks -> conformal mesh -> ANSYS')
    sub=parser.add_subparsers(dest='command',required=True)
    series=sub.add_parser('series');series.add_argument('folder')
    saved=sub.add_parser('solve');saved.add_argument('--run-folder',required=True);saved.add_argument('--timeout',type=int,default=3600)
    r=sub.add_parser('run');r.add_argument('--input',required=True);r.add_argument('--output',required=True);r.add_argument('--config',default='config.local.json');r.add_argument('--series-uid');r.add_argument('--segmentation',help='Explicitly supplied existing multilabel total-task segmentation; never inferred from output files');r.add_argument('--device',default='gpu',choices=['gpu','cpu']);r.add_argument('--solve',action='store_true');r.add_argument('--timeout',type=int,default=3600)
    r.add_argument('--anatomy-json',help='Explicit RAS geometry override, e.g. reviewed edits of an earlier anatomy.json')
    args=parser.parse_args()
    if args.command=='series':
        from .imaging import dicom_series
        print(json.dumps([{**{k:v for k,v in g.items() if k!='files'},'series_uid':uid,'slices':len(g['files'])} for uid,g in dicom_series(args.folder).items()],indent=2,ensure_ascii=False))
    elif args.command=='solve':
        from .replay import solve_saved
        solve_saved(args.run_folder,args.timeout)
    else:run(args)

if __name__=='__main__':main()
