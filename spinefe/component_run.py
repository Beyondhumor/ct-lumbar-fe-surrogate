"""Smoothed bones -> fitted SolidWorks soft tissues/ligaments -> verified previews."""
import argparse
import json
import shutil
import traceback
from pathlib import Path
from datetime import datetime
import numpy as np
import trimesh
import pyvista as pv
from .common import write_json,require,fingerprint
from .components import fit_disc_surfaces,ligament_geometry,evaluate
from .solidworks import SolidWorks
from .meshing import step_surface
from .surface import polydata


COLORS={'bone':'#ded3b9','annulus':'#d88b4c','nucleus':'#4e9ed8',
        'endplate_lower':'#64b7a1','endplate_upper':'#64b7a1','ligament':'#ac6384'}


def contact_checks(root,parts,anatomy,bones):
    contacts=[]
    for p in parts:
        if not p['kind'].startswith('endplate'):continue
        mesh=trimesh.load(root/p['preview_stl'])
        d=next(d for d in anatomy['discs'] if d['name']==p['disc'])
        lower=p['kind']=='endplate_lower'
        field=d['bottom_surface'] if lower else d['top_surface']
        level=d['lower'] if lower else d['upper']
        # Select the outward-facing contact side by face NORMAL, independent of
        # the error being measured; do not discard points with large fit errors.
        facing=mesh.face_normals[:,2]<-.35 if lower else mesh.face_normals[:,2]>.35
        ids=np.unique(mesh.faces[facing]);require(len(ids)>20,p['name']+': no contact face')
        contact=np.vstack([mesh.vertices[ids],mesh.triangles_center[facing]])
        _,distance,_=trimesh.proximity.closest_point(bones[level]['mesh'],contact)
        field_error=abs(contact[:,2]-evaluate(field,contact[:,:2]))
        require(np.percentile(distance,95)<.5,p['name']+': exported endplate/bone fit P95 exceeds .5 mm')
        contacts.append({'part':p['name'],'bone':level,'sample_count':len(contact),
                         'mean_distance_mm':distance.mean(),'p95_distance_mm':np.percentile(distance,95),'max_distance_mm':distance.max(),
                         'cad_to_fitted_surface_p95_z_error_mm':np.percentile(field_error,95),
                         'measurement':'STEP contact-face vertices and centroids selected by outward normal; nearest smoothed bone triangle distance; no samples filtered by distance'})
    return contacts


def partition_checks(parts):
    """OCC solid intersections of annulus/nucleus, independent of rendering."""
    import gmsh
    checks=[]
    for disc in sorted({p['disc'] for p in parts if p['kind']=='annulus'}):
        pair=[next(p for p in parts if p['disc']==disc and p['kind']==kind) for kind in ['annulus','nucleus']]
        gmsh.initialize()
        try:
            gmsh.option.setNumber('General.Terminal',0);gmsh.option.setString('Geometry.OCCTargetUnit','MM')
            objects=[]
            for p in pair:
                entities=gmsh.model.occ.importShapes(p['step'])
                volumes=[e for e in entities if e[0]==3]
                require(len(volumes)==1,'Partition check requires one solid per part');objects.append(volumes)
            common,_=gmsh.model.occ.intersect(objects[0],objects[1])
            overlap=sum(abs(gmsh.model.occ.getMass(*e)) for e in common if e[0]==3)
            fraction=overlap/min(p['volume_mm3'] for p in pair)
            require(fraction<.001,disc+': annulus/nucleus intersection exceeds 0.1%')
            checks.append({'disc':disc,'intersection_volume_mm3':overlap,'relative_to_smaller_part':fraction,
                           'method':'OpenCASCADE Boolean intersection of actual exported STEP solids'})
        finally:gmsh.finalize()
    return checks


def render(root,parts):
    bones=[pv.read(p) for p in (root/'surfaces').glob('*.stl')]
    tissues=[(p,pv.read(root/p['preview_stl'])) for p in parts]
    overview=pv.Plotter(shape=(1,3),off_screen=True,window_size=(1800,1000))
    for col,title in enumerate(['Anterior | reconstructed components','Lateral | curved endplates','Posterior oblique | ligament bundles']):
        overview.subplot(0,col);overview.set_background('#f3f5f8')
        for mesh in bones:overview.add_mesh(mesh,color=COLORS['bone'],smooth_shading=True)
        for p,mesh in tissues:overview.add_mesh(mesh,color=COLORS[p['kind']],smooth_shading=True)
        overview.add_text(title,font_size=13,color='#222222');overview.add_axes()
        if col==0:overview.view_xz(negative=True)
        elif col==1:overview.view_yz()
        else:
            overview.view_isometric();position=np.array(overview.camera_position[0]);focus=np.array(overview.camera_position[1])
            position[1]=focus[1]-abs(position[1]-focus[1]);overview.camera_position=[position,focus,[0,0,1]]
        overview.enable_parallel_projection();overview.camera.zoom(1.1)
    overview.screenshot(root/'assembly_views.png');overview.close()
    detail=pv.Plotter(shape=(1,3),off_screen=True,window_size=(1800,1000))
    anatomy=json.loads((root/'anatomy.json').read_text(encoding='utf-8'))
    centerx=np.mean([d['center_xy'][0] for d in anatomy['discs']])
    def cut_mesh(mesh,color):
        clipped=mesh.clip_closed_surface(normal=[-1,0,0],origin=[centerx,0,0],tolerance=1e-5)
        faces=clipped.faces.reshape(-1,4)[:,1:]
        cap=np.max(abs(clipped.points[faces,0]-centerx),axis=1)<1e-4
        if np.any(~cap):detail.add_mesh(clipped.extract_cells(~cap),color=color,smooth_shading=True)
        if np.any(cap):detail.add_mesh(clipped.extract_cells(cap),color=color,lighting=False)
    detail.subplot(0,0);detail.set_background('#f3f5f8')
    for mesh in bones:cut_mesh(mesh,COLORS['bone'])
    for p,mesh in tissues:
        if p['kind']=='ligament':continue
        cut_mesh(mesh,COLORS[p['kind']])
    detail.view_yz();detail.enable_parallel_projection();detail.camera.zoom(1.1)
    detail.add_text('Sagittal cut | nucleus and endplates',font_size=13,color='#222222');detail.add_axes()
    detail.subplot(0,1);detail.set_background('#f3f5f8')
    first=anatomy['discs'][0]['name']
    for p,mesh in tissues:
        if p['disc']!=first or p['kind']=='ligament':continue
        delta={'annulus':[0,0,0],'nucleus':[32,0,0],'endplate_lower':[0,0,-4],'endplate_upper':[0,0,4]}[p['kind']]
        detail.add_mesh(mesh.copy().translate(delta),color=COLORS[p['kind']],smooth_shading=True)
    detail.view_isometric();detail.enable_parallel_projection();detail.camera.zoom(1.05)
    detail.add_text('Exploded L3-L4 | parts displaced for display',font_size=12,color='#222222');detail.add_axes()
    detail.subplot(0,2);detail.set_background('#f3f5f8')
    for mesh in bones:detail.add_mesh(mesh,color=COLORS['bone'],opacity=.24,smooth_shading=True)
    for p,mesh in tissues:
        if p['kind']=='ligament':detail.add_mesh(mesh,color=COLORS['ligament'],smooth_shading=True)
    detail.view_xz();detail.enable_parallel_projection();detail.camera.zoom(1.1)
    detail.add_text('Ligaments | estimated attachment sites',font_size=13,color='#222222');detail.add_axes()
    detail.screenshot(root/'component_details.png');detail.close()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--surface-run',required=True);parser.add_argument('--anatomy-seed',required=True)
    parser.add_argument('--output',required=True);parser.add_argument('--config',default='config.demo.json')
    a=parser.parse_args();source=Path(a.surface_run).resolve();out=Path(a.output).resolve()
    require(not out.exists(),'Choose a new output directory')
    for folder in ['surfaces','cad','ligaments','display']:(out/folder).mkdir(parents=True,exist_ok=True)
    cfg=json.loads(Path(a.config).read_text(encoding='utf-8-sig'))
    manifest={'status':'running','started_local':datetime.now().isoformat(),'research_ready':False,
              'scope':'geometry reconstruction, native CAD solids and exported-geometry previews; no FE solve',
              'surface_source':str(source),'anatomy_seed':str(Path(a.anatomy_seed).resolve()),
              'anatomy_seed_sha256':fingerprint(a.anatomy_seed),'bone_sha256':{},'stages':{},
              'limitations':['Soft tissues are fitted geometric priors, not segmented from CT/MRI',
                             'Elliptical footprints conservatively approximate shared endplate coverage',
                             'Ligament anchors and bundle dimensions require anatomical review; no physiological slack validated',
                             'No facet articular cartilage or sliding contact reconstructed in this run',
                             'No finite element mesh, loads or solver results generated for these new components']}
    write_json(out/'run.json',manifest)
    try:
        bones={}
        for level in cfg['levels']:
            src=source/'surfaces'/(level+'.stl');require(src.is_file(),'Missing source bone: '+str(src))
            mesh=trimesh.load(src);require(mesh.is_volume,level+': source must be a closed bone solid')
            shutil.copy2(src,out/'surfaces'/src.name);bones[level]={'mesh':mesh};manifest['bone_sha256'][level]=fingerprint(src)
        print('[1/5] Fitting actual smoothed facing bone surfaces',flush=True)
        anatomy=fit_disc_surfaces(json.loads(Path(a.anatomy_seed).read_text(encoding='utf-8-sig')),bones)
        write_json(out/'anatomy.json',anatomy);manifest['stages']['surface_fit']='passed';write_json(out/'run.json',manifest)
        print('[2/5] SolidWorks annulus, nucleus and curved endplates',flush=True)
        sw=SolidWorks(cfg['solidworks']);tissues=sw.tissues(anatomy,out/'cad');write_json(out/'cad/solids.json',tissues)
        manifest['stages']['tissue_solids']='passed';write_json(out/'run.json',manifest)
        print('[3/5] Bone-surface ligament attachments and native solid bundles',flush=True)
        ligaments=ligament_geometry(anatomy,bones)
        ligaments=sw.ligament_solids(ligaments,out/'ligaments');write_json(out/'ligaments/solids.json',ligaments)
        manifest['stages']['ligament_solids']='passed';write_json(out/'run.json',manifest)
        print('[4/5] Re-reading actual STEP geometry and checking volumes/contact fits',flush=True)
        parts=[]
        for p in tissues+ligaments:
            mesh,volume=step_surface(p['step'])
            error=abs(volume/p['volume_mm3']-1);require(error<.001,p['name']+': native/STEP volume mismatch')
            target=out/'display'/(p['name']+'.stl');mesh.export(target)
            item=dict(p,preview_stl=target.relative_to(out).as_posix(),step_volume_mm3=volume,
                      step_relative_volume_error=error,watertight=mesh.is_watertight,preview_sha256=fingerprint(target))
            parts.append(item)
        contacts=contact_checks(out,parts,anatomy,bones)
        write_json(out/'parts.json',parts);write_json(out/'contact_quality.json',contacts)
        write_json(out/'partition_quality.json',partition_checks(parts))
        manifest['stages']['step_geometry_checks']='passed';write_json(out/'run.json',manifest)
        print('[5/5] Rendering actual exported components',flush=True);render(out,parts)
        manifest.update(status='geometry_complete',completed_local=datetime.now().isoformat(),
                        solid_components=len(parts),disc_solids=len(tissues),ligament_bundles=len(ligaments))
        write_json(out/'run.json',manifest);print(out,flush=True)
    except BaseException as e:
        manifest.update(status='failed',error=str(e));write_json(out/'run.json',manifest)
        (out/'failure.txt').write_text(traceback.format_exc(),encoding='utf-8');raise


if __name__=='__main__':main()
