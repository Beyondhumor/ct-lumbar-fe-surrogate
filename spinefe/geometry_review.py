"""One explicitly authorized new case: fresh reconstruction and geometry only.

Does not reuse previous CAD, anatomy seeds, ligament anchors, or solver IDs.
Existing neural segmentation is an explicit, hashed input; inference is not
claimed to have been repeated by this geometry-module test.
"""
from pathlib import Path
from datetime import datetime
import argparse,json,traceback,time,shutil
import numpy as np,trimesh,pyvista as pv
from .common import require,write_json,fingerprint

def ligament_profiles(item):
    """Regenerate profiles after anatomical attachment rules move an anchor."""
    a=np.array(item['anchors_ras_mm']);u=np.linspace(0,1,5)
    path=a[0]+u[:,None]*(a[1]-a[0]);bulge=np.zeros(3)
    if item['type']=='ALL':bulge[1]=1.2
    if item['type']=='PLL':bulge[1]=-1.2
    path+=np.sin(np.pi*u)[:,None]*bulge
    tangent=np.gradient(path,axis=0);tangent/=np.linalg.norm(tangent,axis=1)[:,None]
    width=item['width_mm'];area=item['area_mm2'];thickness=4*area/(np.pi*width)
    profiles=[];theta=np.linspace(0,2*np.pi,25)
    for point,direction in zip(path,tangent):
        axis=np.array([1.,0,0]);axis-=np.dot(axis,direction)*direction
        if np.linalg.norm(axis)<.1:axis=np.cross(direction,[0.,1.,0.])
        axis/=np.linalg.norm(axis);second=np.cross(direction,axis)
        ring=point+np.cos(theta)[:,None]*axis*width/2+np.sin(theta)[:,None]*second*thickness/2
        ring[-1]=ring[0];profiles.append(ring)
    return dict(item,path_ras_mm=path.tolist(),profiles=profiles,thickness_mm=thickness,
                geometry_note='Estimated ligament envelope for inspection; not segmented soft tissue')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--case-id',type=int,required=True);p.add_argument('--ct',required=True)
    p.add_argument('--segmentation',required=True);p.add_argument('--output',required=True)
    p.add_argument('--config',required=True);a=p.parse_args()
    workspace=Path(__file__).resolve().parents[1]
    scope=json.loads((workspace/'cohort/execution_scope.json').read_text(encoding='utf-8'))
    require(a.case_id in scope.get('geometry_review',{}).get('case_ids',[]),'New geometry case not explicitly authorized')
    require(scope['geometry_review'].get('allow_fe_solve') is False,'Geometry review must not authorize solving')
    root=Path(a.output).resolve();require(not root.exists(),'Existing output preserved; select a new revision')
    root.mkdir(parents=True)
    for n in ['surfaces','cad','display','ligaments','mesh_base','mesh']:(root/n).mkdir()
    cfg=json.loads(Path(a.config).read_text(encoding='utf-8-sig'));ct=Path(a.ct).resolve();seg=Path(a.segmentation).resolve()
    report={'case_id':a.case_id,'status':'running','started_local':datetime.now().isoformat(),'scope':'geometry_module_only',
            'source_ct':str(ct),'ct_sha256':fingerprint(ct),'source_segmentation':str(seg),'segmentation_sha256':fingerprint(seg),
            'neural_inference_repeated':False,'existing_anatomy_or_CAD_reused':False,'case09_geometry_or_node_ids_reused':False,
            'solver_run':False,'research_ready':False,'stages':{},'settings':{'surface':cfg['surface'],'anatomy':cfg['anatomy']}}
    start=time.time()
    def status(stage,**extra):
        report.update(status=stage,**extra);write_json(root/'run.json',report);print(stage,flush=True)
    try:
        from .imaging import extract
        from .anatomy import infer,validate
        from .components import fit_disc_surfaces
        from .solidworks import SolidWorks
        from .meshing import step_surface
        from .component_run import contact_checks,partition_checks
        from .bodyfit import build,boundary
        from .ligament_priors import revised
        from .facet_cartilage import add,save
        status('reconstructing_smoothed_bones')
        bones=extract(seg,ct,cfg['levels'],root/'surfaces',cfg['surface'])
        write_json(root/'surface_quality.json',{k:v['report'] for k,v in bones.items()})
        report['bone_sha256']={k:fingerprint(root/'surfaces'/(k+'.stl')) for k in bones}
        report['stages']['surfaces']='passed'
        status('inferring_anatomy_from_this_case')
        anatomy=infer(bones,cfg['anatomy']);write_json(root/'anatomy_seed.json',anatomy)
        anatomy=fit_disc_surfaces(anatomy,bones);validate(anatomy,cfg['levels']);write_json(root/'anatomy.json',anatomy)
        report['stages']['anatomy']='passed'
        status('building_fresh_SolidWorks_tissues')
        sw=SolidWorks(cfg['solidworks']);tissues=sw.tissues(anatomy,root/'cad');parts=[]
        for item in tissues:
            skin,volume=step_surface(item['step']);require(abs(volume/item['volume_mm3']-1)<.001,'STEP/native tissue volume mismatch')
            target=root/'display'/(item['name']+'.stl');skin.export(target)
            parts.append(dict(item,preview_stl=target.relative_to(root).as_posix(),watertight=skin.is_watertight,
                              step_volume_mm3=volume,preview_sha256=fingerprint(target)))
        write_json(root/'parts.json',parts);write_json(root/'cad/solids.json',tissues)
        write_json(root/'endplate_fit.json',contact_checks(root,parts,anatomy,bones))
        write_json(root/'partition_quality.json',partition_checks(parts));report['stages']['native_tissue_solids']='passed'
        status('meshing_this_case_and_detecting_opposing_facets')
        settings={'bone_maxvolume_mm3':2.,'tissue_maxvolume_mm3':.15,'soft_size_mm':.9,'soft_vertical_mm':.7,
                  'cortical_thickness_mm':1.,'facet_opposition_cosine':-.6,'facet_search_distance_mm':2.,'facet_single_connected_patch':True}
        m=build(root,root/'mesh_base',settings)
        # Same geometric rule set as the 09 revision, with THIS case's bones.
        ligs=revised(m,{'capsular_process_anchor_offset_mm':3.,'ssl_engagement_angle_deg':3.})
        require(len(ligs)==22,'Expected 22 rule-generated ligament bundles')
        # Keep the generic geometry-envelope dimensions (including ISL partition),
        # not a fitted patient tissue measurement or a copied 09 attachment.
        for l in ligs:
            if 'area_partition_factor' in l:l['area_mm2']*=l['area_partition_factor']
        ligs=[ligament_profiles(l) for l in ligs];write_json(root/'ligament_geometry.json',ligs)
        m['ligament_geometry']=ligs
        status('generating_four_articular_cartilage_pads')
        add(m,root/'mesh',visible_sheet=True);save(m,root/'mesh')
        for name,b in m['bodies'].items():
            if b['kind']!='facet_cartilage':continue
            target=root/'display'/(name+'.stl');skin=b['skin'].copy();skin.remove_unreferenced_vertices();skin.export(target)
            parts.append({'name':name,'kind':'facet_cartilage','disc':b['disc'],'preview_stl':target.relative_to(root).as_posix(),
                          'volume_mm3':skin.volume,'watertight':skin.is_watertight,'source':'estimated from this case articular bone gap'})
        report['stages']['body_fitted_mesh_and_cartilage']='passed'
        status('building_fresh_SolidWorks_ligament_envelopes')
        ligament_solids=sw.ligament_solids(ligs,root/'ligaments')
        for item in ligament_solids:
            skin,volume=step_surface(item['step']);require(abs(volume/item['volume_mm3']-1)<.001,'STEP/native ligament volume mismatch')
            target=root/'display'/(item['name']+'.stl');skin.export(target)
            parts.append(dict(item,preview_stl=target.relative_to(root).as_posix(),watertight=skin.is_watertight,
                              step_volume_mm3=volume,preview_sha256=fingerprint(target)))
        write_json(root/'parts.json',parts);write_json(root/'ligaments/solids.json',ligament_solids)
        attachments=[]
        for l in ligs:
            for end,(point,level) in enumerate(zip(l['anchors_ras_mm'],l['levels'])):
                skin=m['bodies'][level]['skin'];q,distance,face=trimesh.proximity.closest_point(skin,np.array(point)[None,:])
                require(distance[0]<.05,'Unattached ligament endpoint')
                attachments.append({'ligament':l['name'],'end':end+1,'bone':level,'distance_mm':distance[0],
                                    'triangle_nodes_this_case':skin.faces[face[0]]+m['bodies'][level]['node_offset']})
        write_json(root/'attachment_quality.json',attachments)
        report['stages']['ligament_solids_and_attachments']='passed'
        report.update(status='geometry_complete',completed_local=datetime.now().isoformat(),wall_seconds=time.time()-start,
                      solidworks_tissue_solids=8,solidworks_ligament_solids=22,cartilage_pads=4,bones=3,
                      mesh_nodes=len(m['points']),mesh_tetrahedra=len(m['cells']),interface_pairs=len(m['contacts']),
                      limitations=['Soft tissues and ligament envelopes are geometric priors, not measured soft-tissue segmentation',
                                   'No FE loading or solution; geometry completion does not establish ROM validity'])
        write_json(root/'run.json',report);print('GEOMETRY COMPLETE',root,flush=True)
    except BaseException as e:
        report.update(status='failed',error=str(e),wall_seconds=time.time()-start);write_json(root/'run.json',report)
        (root/'failure.txt').write_text(traceback.format_exc(),encoding='utf-8');raise

if __name__=='__main__':main()
