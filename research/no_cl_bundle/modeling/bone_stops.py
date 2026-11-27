"""Actual opposing CT posterior bone contact; no invented ligament or solid."""
from pathlib import Path
import copy
import numpy as np
import trimesh

def refine_slave_surface(m,pair,level,opposing_bone,distance_mm):
    """Subdivide near-contact proxy triangles without smoothing their geometry."""
    faces=pair['slave_faces'];ids=np.unique(faces);xyz=m['points'][ids]+m['ras_origin_mm']
    _,distance,_=trimesh.proximity.closest_point(opposing_bone,xyz)
    near=np.zeros(len(m['points']),bool);near[ids]=distance<=distance_mm
    selected=np.any(near[faces],axis=1);chosen=faces[selected]
    if not len(chosen):return
    edges,inverse=np.unique(np.sort(chosen[:,[[0,1],[1,2],[2,0]]].reshape(-1,2),axis=1),axis=0,return_inverse=True)
    start=len(m['points']);fresh=start+np.arange(len(edges));mid=fresh[inverse].reshape(-1,3)
    m['points']=np.vstack([m['points'],m['points'][edges].mean(axis=1)])
    i,j,k=chosen.T;ij,jk,ki=mid.T
    children=np.stack([np.c_[i,ij,ki],np.c_[ij,j,jk],np.c_[ki,jk,k],np.c_[ij,jk,ki]],axis=1).reshape(-1,3)
    tri=m['points'][chosen];parent_vector=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
    tri=m['points'][children];child_vector=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]).reshape(-1,4,3)
    assert np.allclose(child_vector.sum(1),parent_vector,rtol=1e-11,atol=1e-11)
    assert np.all(np.einsum('eci,ei->ec',child_vector,parent_vector)>0)
    pair['slave_faces']=np.vstack([faces[~selected],children])
    body=next(b for b in m['rigid_bodies'] if b['name']==level);body['nodes']=np.r_[body['nodes'],fresh]
    m['components'].append({'name':pair['name']+'_refined','kind':'rigid_bone_contact_refinement',
        'node_offset':start,'node_count':len(fresh),'element_count':0})
    m['geometry_report'].setdefault('bone_contact_local_refinement',[]).append({
        'contact':pair['name'],'neutral_surface_distance_threshold_mm':distance_mm,
        'original_slave_triangles':len(faces),'subdivided_parent_triangles':len(chosen),
        'result_slave_triangles':len(pair['slave_faces']),'additional_rigid_owned_midpoint_nodes':len(fresh),
        'triangle_geometry_and_area_preserved_before_proxy_cleanup':True,
        'policy':'one1-to4 subdivision for slave triangles with at least one vertex within threshold of original opposing full bone; exact straight-edge midpoints; no full CT or master-target changes'})

def split_feature_nodes(m,pair,role,level,angle=45.):
    """Separate normal fans at creases without moving any surface point."""
    faces=pair[role+'_faces'].copy();before=m['points'][faces].copy()
    tri=before;normals=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]);normals/=np.linalg.norm(normals,axis=1)[:,None]
    incident={}
    for i,face in enumerate(faces):
        for node in face:incident.setdefault(int(node),[]).append(i)
    added=[];start=len(m['points']);threshold=np.cos(np.deg2rad(angle))
    for node,rows in incident.items():
        groups=[]
        for row in rows:
            for group in groups:
                if np.all(normals[group]@normals[row]>=threshold-1e-12):group.append(row);break
            else:groups.append([row])
        for group in groups[1:]:
            fresh=start+len(added);added.append(m['points'][node].copy())
            for row in group:faces[row,faces[row]==node]=fresh
    if added:
        m['points']=np.vstack([m['points'],added]);body=next(b for b in m['rigid_bodies'] if b['name']==level)
        body['nodes']=np.r_[body['nodes'],np.arange(start,len(m['points']))]
    pair[role+'_faces']=faces
    assert np.array_equal(before,m['points'][faces])
    m['geometry_report'].setdefault('bone_contact_normal_splits',[]).append({'contact':pair['name'],'role':role,
        'angle_degrees':angle,'additional_coincident_FE_nodes':len(added),'surface_coordinates_unchanged':True})

def install(root,model,kn=300.,external_targets=False,two_sided=False,proxy_cleanup=False,split_normals=False,algorithm='augmented_lagrange',slave_refinement_mm=0.):
    if algorithm not in ('augmented_lagrange','penalty'):raise ValueError('Unsupported bone contact algorithm')
    if proxy_cleanup and not two_sided:raise ValueError('Slave contact proxy cleanup requires distinct two-sided slave/master nodes')
    m=copy.deepcopy(model);origin=m['ras_origin_mm'];shifts=m['geometry_report']['original_CT_bone_shifts_z_mm'];reports=[]
    for d in m['anatomy']['discs']:
        groups={};counts={}
        bones={}
        for level in [d['upper'],d['lower']]:
            mesh=trimesh.load(Path(root)/'assets'/(level+'.stl'),force='mesh');mesh.apply_translation([0,0,shifts[level]]);bones[level]=mesh
        for side,level in [('slave',d['lower']),('master',d['upper'])]:
            mesh=bones[level];other=bones[d['upper'] if side=='slave' else d['lower']]
            tri=mesh.triangles;lateral=np.abs(tri[:,:,0]-d['center_xy'][0]).min(1)<=.95*d['radii_xy'][0]
            posterior=tri[:,:,1].min(1)<d['center_xy'][1]-.6*d['radii_xy'][1]
            chosen=np.flatnonzero(lateral&posterior&(mesh.area_faces>1e-10));centers=tri[chosen].mean(1)
            closest,distance,_=trimesh.proximity.closest_point(other,centers)
            radius=np.linalg.norm(tri[chosen]-centers[:,None,:],axis=2).max(1)
            near=distance<=6.+radius
            facing=np.einsum('ij,ij->i',mesh.face_normals[chosen],closest-centers)>0
            facing|=distance<=.1
            mesh=trimesh.Trimesh(mesh.vertices,mesh.faces[chosen[near&facing]],process=False);mesh.remove_unreferenced_vertices()
            assert len(mesh.faces)>0
            offset=len(m['points']);m['points']=np.vstack([m['points'],mesh.vertices-origin]);ids=offset+np.arange(len(mesh.vertices))
            body=next(b for b in m['rigid_bodies'] if b['name']==level);body['nodes']=np.r_[body['nodes'],ids]
            groups[side]=mesh.faces+offset;counts[side]=len(mesh.faces)
            m['components'].append({'name':d['name']+'_posterior_bone_'+side,'kind':'rigid_bone_stop_surface','node_offset':offset,'node_count':len(ids),'element_count':0})
        m['contacts'].append({'name':d['name']+'_posterior_bone_stop','kind':'frictionless','slave_material':None,'master_material':None,
            'slave_faces':groups['slave'],'master_faces':groups['master'],'pinball_mm':3.,'normal_tolerance_mm':.0005,
            'normal_stiffness_mpa_per_mm':float(kn),'foundation_thickness_mm':None,'normal_response':'rigid_bone_penalty_stop' if algorithm=='penalty' else 'rigid_hard_contact',
            'contact_algorithm':algorithm,'detection_method':'surface_projection','numeric_stiffness_update':1,
            'external_rigid_target':bool(external_targets),'initial_penetration_keyopt9':1,
            'target_normal_nodal_detection':False,
            'hard_contact_penetration_gate_mm':.002,'physical_compliance':{'kind':'no cartilage law; actual rigid posterior bone collision stop',
                'kn_units':'N/mm^3 numerical '+algorithm+', not tissue elastic modulus'},
            'source':'original segmented CT triangles facing opposing bone; posterior |x-center_x|<=0.95 radius_x and y<center_y-0.6 radius_y, within6mm plus face radius; surface projection detection; initial minor penetration handling separately declared; no bone vertex movement or closing open gaps'})
        if two_sided:
            # Keep master-only PILO nodes separate from slave shell/MPC nodes.
            # They occupy identical CT coordinates but have distinct FE IDs.
            def duplicate(faces,level,role):
                ids,inverse=np.unique(faces,return_inverse=True);offset=len(m['points'])
                m['points']=np.vstack([m['points'],m['points'][ids]])
                fresh=offset+np.arange(len(ids));body=next(b for b in m['rigid_bodies'] if b['name']==level)
                body['nodes']=np.r_[body['nodes'],fresh]
                m['components'].append({'name':d['name']+'_reverse_bone_'+role,'kind':'rigid_bone_stop_surface',
                    'node_offset':offset,'node_count':len(ids),'element_count':0})
                return offset+inverse.reshape(faces.shape)
            reverse=copy.deepcopy(m['contacts'][-1]);reverse.update(
                name=d['name']+'_reverse_posterior_bone_stop',
                slave_faces=duplicate(groups['master'],d['upper'],'slave'),master_faces=duplicate(groups['slave'],d['lower'],'master'),
                detection_method='gauss',target_normal_nodal_detection=True,
                source='reverse contact on identical original CT triangles with separate FE node IDs; nodal normal-to-target detection checks upper-bone vertices; same ignored initial micro-overlap policy; no duplicated cartilage compliance')
            m['contacts'].append(reverse)
        if slave_refinement_mm>0:
            pairs=m['contacts'][-2:] if two_sided else m['contacts'][-1:]
            for pair in pairs:
                reversed_pair='_reverse_' in pair['name']
                slave_level=d['upper'] if reversed_pair else d['lower']
                master_level=d['lower'] if reversed_pair else d['upper']
                refine_slave_surface(m,pair,slave_level,bones[master_level],slave_refinement_mm)
        if proxy_cleanup:
            for pair,slave_level,master_level in [(m['contacts'][-2],d['lower'],d['upper']),(m['contacts'][-1],d['upper'],d['lower'])]:
                ids=np.unique(pair['slave_faces']);xyz=m['points'][ids]+origin
                depth=trimesh.proximity.signed_distance(bones[master_level],xyz)
                inside=depth>1e-8;changed=ids[inside];before=xyz[inside].copy()
                assert not len(np.intersect1d(ids,np.unique(pair['master_faces'])))
                if len(changed):
                    target=trimesh.Trimesh(m['points']+origin,pair['master_faces'],process=False);target.remove_unreferenced_vertices()
                    closest,distance,_=trimesh.proximity.closest_point(target,before)
                    if distance.max()>.075+1e-9:raise ValueError('Contact proxy correction exceeds0.075mm: '+pair['name'])
                    m['points'][changed]=closest-origin
                else:closest=before.copy();distance=np.zeros(0)
                tri=m['points'][pair['slave_faces']];valid=np.linalg.norm(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]),axis=1)>1e-10
                pair['slave_faces']=pair['slave_faces'][valid];assert len(pair['slave_faces'])>0
                pair.update(detection_method='gauss',target_normal_nodal_detection=True,initial_penetration_keyopt9=0,
                    source='original CT master/target triangles retained; only initially penetrating slave FE proxy nodes projected onto target within0.075mm; originally open nodes not adjusted; no change to full CT bone meshes',
                    initial_contact_policy='only initially penetrating FE slave proxy nodes projected onto the exact opposing CT target within0.075mm; original full bones and all target vertices unchanged; initially open nodes unchanged; KEYOPT9=0; no rotating ignored-penetration offset region')
                m['geometry_report'].setdefault('bone_contact_proxy_cleanup',[]).append({
                    'contact':pair['name'],'slave_body':slave_level,'master_body':master_level,
                    'changed_node_ids_zero_based':changed.tolist(),'coordinates_before_ras_mm':before.tolist(),
                    'coordinates_after_ras_mm':closest.tolist(),'maximum_shift_mm':float(distance.max()) if len(distance) else 0.,
                    'removed_degenerate_proxy_faces':int(np.count_nonzero(~valid)),
                    'original_CT_and_master_triangles_unchanged':True,'initially_open_nodes_unchanged':True})
        if split_normals:
            pairs=m['contacts'][-2:] if two_sided else m['contacts'][-1:]
            for pair in pairs:
                reverse='_reverse_' in pair['name'];slave_level=d['upper'] if reverse else d['lower'];master_level=d['lower'] if reverse else d['upper']
                split_feature_nodes(m,pair,'slave',slave_level)
                split_feature_nodes(m,pair,'master',master_level)
        reports.append({'disc':d['name'],'faces':counts,'kn_n_per_mm3':kn,'external_rigid_target':bool(external_targets),
            'two_sided':bool(two_sided),'algorithm':algorithm,'slave_proxy_cleanup':bool(proxy_cleanup),'reverse_detection':'nodal normal to target' if two_sided else None,
            'model':'actual bone hard stop; no gap reset, no surface smoothing or bone cutting'})
    m['geometry_report']['posterior_bone_stops']=reports
    return m
