"""Reproducible, surface-only comparison using an explicitly chosen prior segmentation."""
import argparse
import json
from datetime import datetime
from pathlib import Path
import numpy as np
import nibabel as nib
import trimesh
import pyvista as pv
from scipy import ndimage
from skimage.morphology import ball
from .common import require,write_json,fingerprint
from .imaging import extract
from .surface import from_mask,polydata,sampled_deviation


def project_reference(mask,affine):
    """Reproduce the source sequence with full-affine coordinates and VTK reduction.

    The source's negative nu is intentionally retained for this comparison only.
    The original positional trimesh decimation call is incompatible with 4.12.2;
    use topology-preserving VTK reduction to the same 40% face target instead.
    """
    xyz=np.argwhere(mask);lo=xyz.min(0);hi=xyz.max(0)+1
    crop=np.pad(mask[tuple(slice(a,b) for a,b in zip(lo,hi))],5)
    crop=ndimage.binary_closing(crop,structure=ball(3))
    crop=ndimage.binary_fill_holes(crop)
    crop=ndimage.binary_closing(crop,structure=ball(2))
    mesh=from_mask(crop,affine,lo-5)
    trimesh.smoothing.filter_taubin(mesh,lamb=.5,nu=-.53,iterations=15)
    p=polydata(mesh).decimate_pro(.6,preserve_topology=True)
    mesh=trimesh.Trimesh(p.points,p.faces.reshape(-1,4)[:,1:],process=True)
    trimesh.smoothing.filter_taubin(mesh,lamb=.5,nu=-.53,iterations=5);mesh.fix_normals()
    return mesh


def render(groups,out):
    # All columns use the same actual coordinates, camera, size and shading.
    plot=pv.Plotter(shape=(2,len(groups)),off_screen=True,window_size=(1800,1100))
    for row in range(2):
        camera=None
        for col,(title,meshes) in enumerate(groups.items()):
            plot.subplot(row,col);plot.set_background('#f2f4f7')
            for mesh in meshes:plot.add_mesh(polydata(mesh),color='#ddd1b5',opacity=1.,smooth_shading=True)
            plot.add_text(title,font_size=14,color='#222222')
            if row==0:plot.view_xz(negative=True)
            else:plot.view_yz()
            if camera is None:
                plot.camera.zoom(1.12);camera=plot.camera_position
            else:plot.camera_position=camera
            plot.enable_parallel_projection();plot.add_axes()
    plot.screenshot(out/'comparison.png');plot.close()
    revised=list(groups.values())[-1]
    plot=pv.Plotter(shape=(1,3),off_screen=True,window_size=(1800,950))
    for col,title in enumerate(['Revised | anterior','Revised | lateral','Revised | oblique']):
        plot.subplot(0,col);plot.set_background('#f2f4f7')
        for mesh in revised:plot.add_mesh(polydata(mesh),color='#ddd1b5',opacity=1.,smooth_shading=True)
        plot.add_text(title,font_size=16,color='#222222');plot.add_axes()
        if col==0:plot.view_xz(negative=True)
        elif col==1:plot.view_yz()
        else:plot.view_isometric()
        plot.enable_parallel_projection();plot.camera.zoom(1.08)
    plot.screenshot(out/'revised_views.png');plot.close()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-run',required=True);parser.add_argument('--output',required=True)
    parser.add_argument('--config',default='config.demo.json');parser.add_argument('--project-scripts',required=True)
    a=parser.parse_args();source=Path(a.source_run).resolve();out=Path(a.output).resolve()
    require(not out.exists(),'Choose a new surface-review output directory')
    (out/'surfaces').mkdir(parents=True);(out/'project_reference').mkdir()
    cfg=json.loads(Path(a.config).read_text(encoding='utf-8-sig'))
    seg=source/'images/segmentation.nii.gz';ct=source/'images/ct.nii.gz'
    manifest={'status':'running','scope':'surface reconstruction only; no CAD, volume mesh, or solver results regenerated',
              'started_local':datetime.now().isoformat(),'research_ready':False,'source_run':source,
              'segmentation_sha256':fingerprint(seg),'ct_sha256':fingerprint(ct),'surface_config':cfg['surface'],
              'reference_adaptations':['full NIfTI affine preserved','VTK topology-preserving reduction to 40% replaces incompatible trimesh positional decimation call'],
              'source_scripts':{}}
    for name in ['全自动建模.py','全自动后处理.py']:
        p=Path(a.project_scripts)/name;manifest['source_scripts'][name]={'path':p,'sha256':fingerprint(p)}
    write_json(out/'run.json',manifest)
    try:
        bones=extract(seg,ct,cfg['levels'],out/'surfaces',cfg['surface'])
        write_json(out/'surfaces/quality.json',{k:v['report'] for k,v in bones.items()})
        im=nib.load(seg);data=np.asanyarray(im.dataobj)
        from totalsegmentator.map_to_binary import class_map
        mapping={v:k for k,v in class_map['total'].items()};reference=[];old=[];metrics={}
        for level in cfg['levels']:
            mask=data==mapping['vertebrae_'+level]
            cc,_=ndimage.label(mask);sizes=np.bincount(cc.ravel());sizes[0]=0;mask=cc==sizes.argmax()
            m=project_reference(mask,im.affine);m.export(out/'project_reference'/(level+'.stl'));reference.append(m)
            old.append(trimesh.load(source/'surfaces'/(level+'.stl')))
            points=np.argwhere(mask);lo=points.min(0);hi=points.max(0)+1
            raw=from_mask(np.pad(mask[tuple(slice(x,y) for x,y in zip(lo,hi))],1),im.affine,lo-1)
            metrics[level]={'volume_change_fraction':m.volume/raw.volume-1,'watertight':m.is_watertight,
                            'surface_deviation':sampled_deviation(raw,m),'raw_euler_number':raw.euler_number,'euler_number':m.euler_number}
        write_json(out/'project_reference/quality.json',metrics)
        render({'Previous version':old,'Project sequence (adapted)':reference,'Revised surface': [b['mesh'] for b in bones.values()]},out)
        manifest['status']='surface_review_complete';manifest['completed_local']=datetime.now().isoformat()
        manifest['surface_files']={level:fingerprint(out/'surfaces'/(level+'.stl')) for level in cfg['levels']}
        write_json(out/'run.json',manifest)
        print(out,flush=True)
    except BaseException as e:
        manifest.update(status='failed',error=str(e));write_json(out/'run.json',manifest);raise


if __name__=='__main__':main()
