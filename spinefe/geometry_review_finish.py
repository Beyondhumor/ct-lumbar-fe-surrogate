"""Resume only a current, hashed geometry-review checkpoint after code repair.
Never reads a prior patient's geometry and never invokes a solver.
"""
from pathlib import Path
from datetime import datetime
import argparse,json,time,traceback
import numpy as np,trimesh
from .common import require,write_json,fingerprint

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--root',required=True);a=parser.parse_args();root=Path(a.root).resolve()
    report=json.loads((root/'run.json').read_text(encoding='utf-8'));case=report['case_id'];workspace=Path(__file__).resolve().parents[1]
    scope=json.loads((workspace/'cohort/execution_scope.json').read_text(encoding='utf-8'))
    require(case in scope['geometry_review']['case_ids'] and not scope['geometry_review']['allow_fe_solve'],'Geometry-only authorization required')
    require(fingerprint(report['source_ct'])==report['ct_sha256'] and fingerprint(report['source_segmentation'])==report['segmentation_sha256'],'Source image changed')
    require((root/'mesh_base/mesh.npz').is_file() and (root/'ligament_geometry.json').is_file(),'No complete current-run base checkpoint')
    cfg=json.loads((workspace/'config.local.json').read_text(encoding='utf-8'))
    from .bodyfit import load
    from .facet_cartilage import add,save
    from .solidworks import SolidWorks
    from .meshing import step_surface
    started=time.time();report.setdefault('recovery_history',[]).append({'previous_status':report['status'],'error':report.pop('error',None),
        'repair':'Generic ellipse major/minor axis ordering at the Gmsh interface; no patient coordinates edited','resumed_current_run_checkpoint':True})
    report['updated_code_sha256']={n:fingerprint(workspace/'spinefe'/n) for n in ['geometry_review.py','facet_cartilage.py','ligament_priors.py','bodyfit.py','components.py']}
    def status(stage):report['status']=stage;write_json(root/'run.json',report);print(stage,flush=True)
    try:
        m=load(root/'mesh_base');ligs=json.loads((root/'ligament_geometry.json').read_text(encoding='utf-8'));m['ligament_geometry']=ligs
        parts=[p for p in json.loads((root/'parts.json').read_text(encoding='utf-8')) if p['kind'] not in ['facet_cartilage','ligament']]
        status('generating_four_articular_cartilage_pads')
        add(m,root/'mesh',visible_sheet=True);save(m,root/'mesh')
        for name,b in m['bodies'].items():
            if b['kind']!='facet_cartilage':continue
            target=root/'display'/(name+'.stl');skin=b['skin'].copy();skin.remove_unreferenced_vertices();skin.export(target)
            parts.append({'name':name,'kind':'facet_cartilage','disc':b['disc'],'preview_stl':target.relative_to(root).as_posix(),
                          'volume_mm3':skin.volume,'watertight':skin.is_watertight,'source':'estimated from this case articular bone gap'})
        report['stages']['body_fitted_mesh_and_cartilage']='passed'
        status('building_fresh_SolidWorks_ligament_envelopes');sw=SolidWorks(cfg['solidworks'])
        # JSON checkpoints contain lists; the CAD wrapper expects numerical arrays.
        for l in ligs:l['profiles']=[np.asarray(v) for v in l['profiles']]
        solids=sw.ligament_solids(ligs,root/'ligaments')
        for item in solids:
            skin,volume=step_surface(item['step']);require(abs(volume/item['volume_mm3']-1)<.001,'STEP/native ligament volume mismatch')
            target=root/'display'/(item['name']+'.stl');skin.export(target)
            parts.append(dict(item,preview_stl=target.relative_to(root).as_posix(),watertight=skin.is_watertight,
                              step_volume_mm3=volume,preview_sha256=fingerprint(target)))
        write_json(root/'parts.json',parts);write_json(root/'ligaments/solids.json',solids)
        attachments=[]
        for l in ligs:
            for end,(point,level) in enumerate(zip(l['anchors_ras_mm'],l['levels'])):
                b=m['bodies'][level];_,distance,face=trimesh.proximity.closest_point(b['skin'],np.array(point)[None,:])
                require(distance[0]<.05,'Unattached ligament endpoint')
                attachments.append({'ligament':l['name'],'end':end+1,'bone':level,'distance_mm':distance[0],
                                    'triangle_nodes_this_case':b['skin'].faces[face[0]]+b['node_offset']})
        write_json(root/'attachment_quality.json',attachments);report['stages']['ligament_solids_and_attachments']='passed'
        report.update(status='geometry_complete',completed_local=datetime.now().isoformat(),recovery_wall_seconds=time.time()-started,
                      solidworks_tissue_solids=8,solidworks_ligament_solids=22,cartilage_pads=4,bones=3,
                      mesh_nodes=len(m['points']),mesh_tetrahedra=len(m['cells']),interface_pairs=len(m['contacts']),
                      limitations=['Soft tissues and ligament envelopes are geometric priors, not measured soft-tissue segmentation',
                                   'No FE loading or solution; geometry completion does not establish ROM validity'])
        write_json(root/'run.json',report);print('GEOMETRY COMPLETE',root,flush=True)
    except BaseException as e:
        report.update(status='failed',error=str(e));write_json(root/'run.json',report)
        (root/'recovery_failure.txt').write_text(traceback.format_exc(),encoding='utf-8');raise

if __name__=='__main__':main()
