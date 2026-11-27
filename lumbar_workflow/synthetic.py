"""Entirely analytic two-disc smoke example, containing no patient information."""
from pathlib import Path
import json
import numpy as np
from .api import backend,solve_model
from .model_io import save_model,export_mesh

def make_synthetic():
    pb=backend();from disc_mesh import build_disc
    discs=[];points=[];cells=[];materials=[];components=[]
    bodyids={k:[] for k in ('L3','L4','L5')}
    for level,upper,lower,z in [('L3_L4','L3','L4',40.),('L4_L5','L4','L5',0.)]:
        d={'name':level,'upper':upper,'lower':lower,'center_xy':[0.,0.],
           'radii_xy':[20.,15.],'nucleus_radius_fraction':float(np.sqrt(.4)),
           'endplate_thickness_mm':.5}
        for side,height in [('bottom',z),('top',z+10.)]:
            d[side+'_surface']=pb.surface(np.zeros(2),np.array(d['radii_xy']),np.full(5,height))
        b=build_disc(d,theta=12,np_rings=1,af_rings=1,soft_layers=2,ep_layers=1)
        offset=sum(len(p) for p in points)
        points.append(b['points']);cells.append(b['cells']+offset);materials.append(b['materials'])
        components.append({'name':level,'kind':'disc','node_offset':offset,'node_count':len(b['points'])})
        bodyids[lower].extend((b['bottom_nodes']+offset).tolist());bodyids[upper].extend((b['top_nodes']+offset).tolist());discs.append(d)
    xyz=np.vstack(points).tolist();pilots={};markers={}
    def add(coords,body):
        ids=list(range(len(xyz),len(xyz)+len(coords)));xyz.extend(np.asarray(coords).tolist());bodyids[body].extend(ids);return ids
    for body,z in [('L3',65.),('L4',25.),('L5',-15.)]:
        ids=add([[0,0,z],[5,0,z],[0,5,z],[0,0,z+5]],body);pilots[body]=ids[0];markers[body]=np.array(ids)
    links=[];contacts=[]
    anchors=[('ALL_L',-5,15),('ALL_R',5,15),('PLL',0,-12),('LF_L',-8,-18),('LF_R',8,-18),('ISL',0,-25),('SSL',0,-30),('ITL_L',-25,-5),('ITL_R',25,-5)]
    for d,z in zip(discs,(40.,0.)):
        for name,x,y in anchors:
            a=add([[x,y,z]],d['lower'])[0];b=add([[x,y,z+10]],d['upper'])[0]
            links.append({'name':d['name']+'_'+name,'nodes':[a,b],'young_mpa':80. if name.startswith('ALL') else 15.,'area_mm2':5.})
        for side,x in [('L',-15.),('R',15.)]:
            tri=np.array([[x-2,-20,z+4],[x+2,-20,z+4],[x,-16,z+4]])
            slave=add(tri,d['lower']);master=add(tri+[0,0,.6],d['upper'])
            contacts.append({'name':d['name']+'_'+side,'slave_faces':np.array([slave]),'master_faces':np.array([master]),'normal_stiffness_mpa_per_mm':125.})
    load=add([[-5,-5,80],[5,-5,80],[0,5,80]],'L3')
    m={'points':np.asarray(xyz,float),'cells':np.vstack(cells),'materials':np.concatenate(materials),
       'tissue_roles':np.concatenate(materials),'anatomy':{'discs':discs},'components':components,
       'rigid_bodies':[{'name':name,'pilot_node':pilots[name],'nodes':np.asarray(bodyids[name])} for name in ('L3','L4','L5')],
       'marker_nodes':markers,'links':links,'contacts':contacts,'load_faces':np.asarray([load]),
       'ras_origin_mm':np.zeros(3),'geometry_report':{'synthetic':True},'fixed_rigid_bodies':['L5'],'load_rigid_body':'L3'}
    return pb.study.quad.elevate(m)

def run(output):
    out=Path(output);out.mkdir(parents=True,exist_ok=False)
    m=make_synthetic();save_model(m,out/'model');export_mesh(m,out/'mesh.vtu')
    values={'DHI_ratio34':1.1,'DHI_ratio45':1.1,'AF_E34_mpa':2.5,'AF_E45_mpa':2.,'NP_E34_mpa':.8,'NP_E45_mpa':.7}
    (out/'inputs.json').write_text(json.dumps(values,indent=2),encoding='utf8')
    y=solve_model(out/'model',values)
    (out/'outputs.json').write_text(json.dumps({'synthetic_only':True,'outputs':y},indent=2,allow_nan=False),encoding='utf8')
    print('Synthetic FE smoke example completed:',len(y),'outputs. No patient data used.')
