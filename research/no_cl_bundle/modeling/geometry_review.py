"""Geometry transport, initial facet-gap checks and inspectable geometry files."""
from pathlib import Path
import numpy as np
import trimesh
import analysis_engine as a

def review(root,m):
    shifts=m['geometry_report'].get('original_CT_bone_shifts_z_mm',m['geometry_report']['DHI_morph']['bone_translation_z_mm']);contacts=[]
    for c in m['contacts']:
        tri=m['points'][c['slave_faces']];master=m['points'][c['master_faces']]
        normal=np.cross(tri[0,1]-tri[0,0],tri[0,2]-tri[0,0]);normal/=np.linalg.norm(normal)
        gap=float((master[0,0]-tri[0,0])@normal)
        # Initial interference is rejected rather than silently changing gap.
        contacts.append({'name':c['name'],'normal_gap_mm':gap,'passed':gap>=-1e-6})
    from rom106_research.facet_rebuild import _direction_collision
    meshes={level:trimesh.load(Path(root)/'assets'/(level+'.stl'),force='mesh') for level in ['L3','L4','L5']}
    for level,mesh in meshes.items():mesh.apply_translation([0,0,shifts[level]])
    bones=[]
    for d in m['anatomy']['discs']:
        upper=meshes[d['upper']];lower=meshes[d['lower']]
        threshold=float(max(upper.bounds[1,1],lower.bounds[1,1])+1)
        one=_direction_collision(upper,lower,threshold,.075);two=_direction_collision(lower,upper,threshold,.075)
        bones.append({'disc':d['name'],'upper_into_lower':one,'lower_into_upper':two,
            'passed':one['passed'] and two['passed']})
    return {'passed':all(c['passed'] for c in contacts) and all(b['passed'] for b in bones),
        'contacts':contacts,'posterior_bone_collision':bones,'tolerance_mm':.075,
        'policy':'no neutral facet re-zeroing; bidirectional full-bone overlap-AABB ROI sample check, not just facet patches; reject initial penetration and confirmed bone collision',
        'bone_shifts_z_mm':shifts}

def export_geometry(root,m,out):
    out=Path(out);dest=out/'geometry';dest.mkdir();shifts=m['geometry_report'].get('original_CT_bone_shifts_z_mm',m['geometry_report']['DHI_morph']['bone_translation_z_mm']);origin=m['ras_origin_mm']
    import meshio
    meshio.write(dest/'L3_L5_disc_mesh.vtu',meshio.Mesh(m['points']+origin,[('tetra10',m['quadratic_cells'])],cell_data={'material':[m['materials']]}))
    for level in ['L3','L4','L5']:
        mesh=trimesh.load(Path(root)/'assets'/(level+'.stl'),force='mesh');mesh.apply_translation([0,0,shifts[level]]);mesh.export(dest/(level+'.stl'))
    for d in m['anatomy']['discs']:
        comp=next(c for c in m['components'] if c['name']==d['name']);lo=comp['node_offset'];hi=lo+comp['node_count']
        own=np.all((m['cells']>=lo)&(m['cells']<hi),axis=1)
        for mat,label in [(3,'annulus'),(4,'nucleus'),(5,'endplates')]:
            selected=m['cells'][own&(m.get('tissue_roles',m['materials'])==mat)];pat=np.array([[1,2,3],[0,3,2],[0,1,3],[0,2,1]])
            faces=selected[:,pat].reshape(-1,3);_,first,counts=np.unique(np.sort(faces,axis=1),axis=0,return_index=True,return_counts=True)
            surf=trimesh.Trimesh(m['points']+origin,faces[first[counts==1]],process=False);surf.remove_unreferenced_vertices();surf.export(dest/(d['name']+'_'+label+'.stl'))

def loaded_review(root,m,u):
    """Sample actual closed bone surfaces after the solved rigid motion."""
    shifts=m['geometry_report'].get('original_CT_bone_shifts_z_mm',m['geometry_report']['DHI_morph']['bone_translation_z_mm'])
    origin=m['ras_origin_mm'];rot,translation,_=a.kinematics(m,u);meshes={}
    for level in ['L3','L4','L5']:
        mesh=trimesh.load(Path(root)/'assets'/(level+'.stl'),force='mesh');mesh.apply_translation([0,0,shifts[level]])
        mesh.vertices=(mesh.vertices-origin)@rot[level].T+translation[level]+origin;meshes[level]=mesh
    from rom106_research.facet_rebuild import _direction_collision
    rows=[]
    for d in m['anatomy']['discs']:
        upper,lower=meshes[d['upper']],meshes[d['lower']];y=float(max(upper.bounds[1,1],lower.bounds[1,1])+1)
        checks=[_direction_collision(upper,lower,y,.075),_direction_collision(lower,upper,y,.075)]
        rows.append({'disc':d['name'],'max_confirmed_intrusion_mm':max(v['maximum_confirmed_intrusion_mm'] for v in checks),
            'passed':all(v['passed'] for v in checks),'bidirectional_details':checks})
    return {'passed':all(v['passed'] for v in rows),'discs':rows,'tolerance_mm':.075,
        'scope':'bidirectional full-bone surface vertices, face centroids and edge-midpoint sampling in overlapping AABB; positive VTK witnesses independently confirmed by Trimesh; not an exact intersection-free proof'}
