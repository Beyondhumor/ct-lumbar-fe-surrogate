"""Render the actual generated new-case geometry and write an offline viewer."""
from pathlib import Path
import sys,json,argparse,html
import numpy as np,trimesh,pyvista as pv
from .common import write_json
from .surface import polydata

COLORS={'bone':'#ded4bd','annulus':'#d78b44','nucleus':'#439ad1','endplate_lower':'#77bba1',
        'endplate_upper':'#77bba1','facet_cartilage':'#a971bd','ligament':'#439763'}
LABELS={'bone':'骨骼','annulus':'纤维环','nucleus':'髓核','endplate_lower':'终板','endplate_upper':'终板',
        'facet_cartilage':'关节软骨估计层','ligament':'韧带估计包络'}

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--root',required=True);a=parser.parse_args();root=Path(a.root)
    run=json.loads((root/'run.json').read_text(encoding='utf-8'));assert run['status']=='geometry_complete'
    case=run['case_id'];parts=json.loads((root/'parts.json').read_text(encoding='utf-8'))
    objects=[]
    # Merge STL's duplicated triangle vertices without changing its surface.
    # This permits correct shared-vertex normals and closed-section rendering.
    for path in sorted((root/'surfaces').glob('*.stl')):objects.append({'name':path.stem,'kind':'bone','mesh':trimesh.load(path,process=True)})
    for p in parts:objects.append(dict(name=p['name'],kind=p['kind'],mesh=trimesh.load(root/p['preview_stl'],process=True)))
    plot=pv.Plotter(shape=(1,3),off_screen=True,window_size=(1920,1000),border=False)
    for col,(title,view) in enumerate([('Anterior | actual generated solids','front'),('Lateral | fitted soft tissues','side'),('Posterior | ligament attachments','back')]):
        plot.subplot(0,col);plot.set_background('#f3f5f8')
        for p in objects:
            plot.add_mesh(polydata(p['mesh']),color=COLORS[p['kind']],smooth_shading=True)
        plot.add_text('Case %02d - %s'%(case,title),font_size=13,color='#203349');plot.add_axes()
        if view=='front':plot.view_xz(negative=True)
        elif view=='side':plot.view_yz()
        else:
            plot.view_isometric();pos=np.array(plot.camera_position[0]);foc=np.array(plot.camera_position[1]);pos[1]=foc[1]-abs(pos[1]-foc[1]);plot.camera_position=[pos,foc,[0,0,1]]
        plot.enable_parallel_projection();plot.camera.zoom(1.12)
    plot.screenshot(root/'assembly_views.png');plot.close()
    # Sagittal section, exposed articular pads, and unambiguous ligament axes.
    anatomy=json.loads((root/'anatomy.json').read_text(encoding='utf-8'));x=np.mean([d['center_xy'][0] for d in anatomy['discs']])
    detail=pv.Plotter(shape=(1,3),off_screen=True,window_size=(1920,1000),border=False)
    detail.subplot(0,0);detail.set_background('#f3f5f8')
    for p in objects:
        if p['kind']=='ligament':continue
        mesh=polydata(p['mesh']);clipped=mesh.clip_closed_surface(normal=[1,0,0],origin=[x,0,0]).triangulate()
        triangles=clipped.faces.reshape(-1,4)[:,1:]
        cap=np.max(abs(clipped.points[triangles,0]-x),axis=1)<1e-4
        if np.any(~cap):detail.add_mesh(clipped.extract_cells(~cap),color=COLORS[p['kind']],smooth_shading=True)
        if np.any(cap):detail.add_mesh(clipped.extract_cells(cap),color=COLORS[p['kind']],lighting=False)
    detail.view_yz(negative=True);detail.enable_parallel_projection();detail.add_axes();detail.add_text('Sagittal cut | nucleus / annulus / endplates',font_size=13,color='#203349')
    detail.subplot(0,1);detail.set_background('#f3f5f8')
    for p in objects:
        if p['kind']=='bone':detail.add_mesh(polydata(p['mesh']),color=COLORS['bone'],opacity=.18,smooth_shading=True)
        elif p['kind']=='facet_cartilage':detail.add_mesh(polydata(p['mesh']),color=COLORS[p['kind']],smooth_shading=True)
    detail.view_isometric();detail.enable_parallel_projection();detail.add_axes();detail.add_text('4 estimated articular cartilage pads',font_size=13,color='#203349')
    detail.subplot(0,2);detail.set_background('#f3f5f8')
    for p in objects:
        if p['kind']=='bone':detail.add_mesh(polydata(p['mesh']),color=COLORS['bone'],opacity=.18,smooth_shading=True)
    ligs=json.loads((root/'ligament_geometry.json').read_text(encoding='utf-8'))
    for l in ligs:
        anchors=np.array(l['anchors_ras_mm']);detail.add_mesh(pv.lines_from_points(anchors),color=COLORS['ligament'],line_width=5)
        detail.add_points(anchors,color='#cc5146',point_size=8,render_points_as_spheres=True)
    detail.view_xz();detail.enable_parallel_projection();detail.add_axes();detail.add_text('22 ligament axes | 44 attached endpoints',font_size=13,color='#203349')
    detail.screenshot(root/'component_details.png');detail.close()
    # A third image deliberately exposes the raw segmentation surface vs smoothing.
    import nibabel as nib
    from scipy import ndimage
    from .surface import from_mask
    im=nib.load(run['source_segmentation']);data=np.asanyarray(im.dataobj)
    comp=pv.Plotter(shape=(1,2),off_screen=True,window_size=(1600,1000),border=False)
    for col,title in enumerate(['Original segmentation surface','Reconstructed and smoothed bones']):
        comp.subplot(0,col);comp.set_background('#f3f5f8')
        for level,label in [('L3',29),('L4',28),('L5',27)]:
            if col:
                m=next(p['mesh'] for p in objects if p['name']==level)
            else:
                mask=data==label;cc,_=ndimage.label(mask);s=np.bincount(cc.ravel());s[0]=0;mask=cc==s.argmax();v=np.argwhere(mask);lo=v.min(0);hi=v.max(0)+1
                m=from_mask(np.pad(mask[tuple(slice(l,h) for l,h in zip(lo,hi))],1),im.affine,lo-1)
            comp.add_mesh(polydata(m),color=COLORS['bone'],smooth_shading=False)
        comp.add_text(title,font_size=15,color='#203349');comp.view_isometric();comp.enable_parallel_projection();comp.add_axes()
    comp.link_views();comp.reset_camera();comp.screenshot(root/'bone_smoothing_comparison.png');comp.close()
    # Self-contained Plotly: no server, no CDN, original exported surface triangles.
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'.deps/geometry_viewer'))
    import plotly.graph_objects as go
    fig=go.Figure();kinds=[]
    for p in objects:
        mesh=p['mesh'];v=np.asarray(mesh.vertices,dtype=np.float32);f=np.asarray(mesh.faces,dtype=np.int32);kind=p['kind'];kinds.append(kind)
        fig.add_trace(go.Mesh3d(x=v[:,0],y=v[:,1],z=v[:,2],i=f[:,0],j=f[:,1],k=f[:,2],name=p['name'],legendgroup=kind,
                               color=COLORS[kind],opacity=1.,flatshading=False,showlegend=True,
                               lighting=dict(ambient=.45,diffuse=.8,specular=.12,roughness=.75),hovertemplate=p['name']+'<extra></extra>'))
    buttons=[]
    for title,visible,opacity in [('全部构件',[True]*len(kinds),[1.]*len(kinds)),
                                  ('骨骼透明',[True]*len(kinds),[.16 if k=='bone' else 1. for k in kinds]),
                                  ('只看软组织',[k!='bone' for k in kinds],[1.]*len(kinds)),
                                  ('只看骨骼',[k=='bone' for k in kinds],[1.]*len(kinds)),
                                  ('韧带及附着',[k in ['bone','ligament'] for k in kinds],[.15 if k=='bone' else 1. for k in kinds]),
                                  ('关节软骨',[k in ['bone','facet_cartilage'] for k in kinds],[.15 if k=='bone' else 1. for k in kinds])]:
        buttons.append(dict(label=title,method='restyle',args=[{'visible':visible,'opacity':opacity}]))
    fig.update_layout(title='第%02d例｜自动化生成的新模型｜几何检查，未求解'%case,
                      scene=dict(aspectmode='data',xaxis_title='RAS X / mm',yaxis_title='RAS Y / mm',zaxis_title='RAS Z / mm',
                                 camera=dict(eye=dict(x=1.4,y=-1.7,z=.8))),margin=dict(l=0,r=0,t=85,b=0),
                      paper_bgcolor='#f3f5f8',legend=dict(groupclick='toggleitem',itemsizing='constant'),
                      updatemenus=[dict(type='buttons',direction='right',buttons=buttons,x=0,y=1.07)],height=900)
    fig.write_html(root/'model_review.html',include_plotlyjs=True,full_html=True,config={'displaylogo':False,'responsive':True})
    # Native VTK assembly, with separate named surfaces, for local scientific viewers.
    block=pv.MultiBlock({p['name']:polydata(p['mesh']) for p in objects});block.save(root/'assembly.vtm')
    scene=trimesh.Scene()
    origin=np.vstack([o['mesh'].bounds for o in objects]).mean(0)
    for p in objects:
        mesh=p['mesh'].copy();mesh.vertices=(mesh.vertices-origin)*.001;mesh.visual.face_colors=trimesh.visual.color.hex_to_rgba(COLORS[p['kind']]);scene.add_geometry(mesh,node_name=p['name'],geom_name=p['name'])
    (root/'assembly.glb').write_bytes(scene.export(file_type='glb'))
    write_json(root/'viewer_manifest.json',{'case_id':case,'surface_objects':len(objects),'bone_objects':3,'tissue_solids':8,'cartilage_pads':4,'ligament_envelopes':22,
                                         'html_self_contained':True,'viewer_mesh_decimation':False,'glb_units':'metres, translated to local centre',
                                         'glb_ras_origin_mm':origin,'solver_run':False})
    print('VIEWER COMPLETE',root,flush=True)

if __name__=='__main__':main()
