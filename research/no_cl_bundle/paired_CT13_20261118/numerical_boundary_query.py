"""Arithmetic on-boundary classification for binary-label shared bone skins.

No source file or geometry is edited. The .075 mm physical penetration rule
and independent Trimesh confirmation of actual interior witnesses are retained.
Only a VTK-inside/Trimesh-outside disagreement inside an analytically bounded
STL float32 coordinate zone is classified as on-boundary. Larger disagreements
remain errors. Every raw positive witness is retained in the audit record.
"""
from pathlib import Path
import sys,hashlib
import numpy as np
import trimesh
from spinefe.cad_sampling import distance_inside as _RAW_DISTANCE_INSIDE
import rom106_research.facet_rebuild as _original_module

_ORIGINAL_DIRECTION_COLLISION=_original_module._direction_collision
_ORIGINAL_SOURCE=Path(_original_module.__file__)
_INSTALLED=[]
QUERY_LOG=[]
def _sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def boundary_zone(*arrays):
    maximum=max(float(np.max(np.abs(np.asarray(a,float)))) for a in arrays if np.size(a))
    magnitude=np.float32(maximum)
    ulp=float(np.nextafter(magnitude,np.float32(np.inf),dtype=np.float32)-magnitude)
    zone=4.*np.sqrt(3.)*ulp
    if not (np.isfinite(zone) and 0<zone<.001):
        raise ValueError('STL arithmetic boundary zone invalid or >=0.001mm')
    return {'coordinate_max_abs_mm':maximum,'float32_coordinate_max_ULP_mm':ulp,
            'boundary_zone_mm':float(zone),'definition':'4 * sqrt(3) * max float32 coordinate ULP',
            'zone_upper_bound_mm':.001}

def policy():
    return {'algorithm':'Original full-bone triangle sampling and physical intrusion gate; resolve only independent inside-classifier disagreement within analytically bounded STL coordinate boundary zone.',
      'original_module':str(_ORIGINAL_SOURCE),'original_module_sha256':_sha(_ORIGINAL_SOURCE),
      'this_module':str(Path(__file__)),'this_module_sha256':_sha(__file__),
      'zone_definition':'4 * sqrt(3) * max float32 coordinate ULP across both queried bone skins/sample coordinates; require zone<0.001mm',
      'zone_scope':'Numerical on-boundary classification only; never positive physiologic clearance or cartilage thickness',
      'physical_penetration_tolerance_mm':.075,'physical_threshold_changed':False,
      'geometry_changed':False,'labels_pose_DHI_material_facet_load_ligament_changed':False,
      'independent_backend':'Trimesh.contains on every VTK positive-distance witness; Trimesh.proximity.closest_point verifies every unconfirmed witness distance',
      'beyond_boundary_zone_disagreement':'Raise ValueError, unchanged need for investigation',
      'deep_inside_physical_gate':'All independently confirmed inside witnesses remain subject to original caller tolerance; no boundary-zone cancellation of confirmed interior points',
      'installed_references':list(_INSTALLED),'patched_modules':sorted({r.split(' (')[0].rsplit('.',1)[0] for r in _INSTALLED})}

def _classify_positive(other,points,distance,inside,zone):
    raw_ids=np.flatnonzero(inside&(distance>0.))
    confirmed=other.contains(points[raw_ids]) if len(raw_ids) else np.empty(0,bool)
    unconfirmed=raw_ids[~confirmed]
    independent_distance=trimesh.proximity.closest_point(other,points[unconfirmed])[1] if len(unconfirmed) else np.empty(0,float)
    within=np.maximum(distance[unconfirmed],independent_distance)<=zone
    evidence=[{'sample_index':int(i),'point_ras_mm':points[i].tolist(),'VTK_inside':True,
        'VTK_distance_mm':float(distance[i]),'Trimesh_inside':bool(ok),
        'classification':'independently_confirmed_inside' if ok else 'on_boundary'}
        for i,ok in zip(raw_ids,confirmed)]
    byid={r['sample_index']:r for r in evidence}
    for i,d in zip(unconfirmed,independent_distance):byid[int(i)]['independent_nearest_triangle_distance_mm']=float(d)
    if len(unconfirmed) and not within.all():
        bad=unconfirmed[~within]
        raise ValueError('VTK/Trimesh inside disagreement exceeds arithmetic STL boundary zone: '+repr({
           'zone_mm':zone,'samples':bad.tolist(),'VTK_distance_mm':distance[bad].tolist(),
           'independent_distance_mm':independent_distance[~within].tolist()}))
    return raw_ids,raw_ids[confirmed],unconfirmed,evidence

def _direction_collision(surface,other,posterior_y,tolerance):
    other=other.copy();other.remove_unreferenced_vertices()
    triangles=surface.triangles;box=other.bounds
    mask=((triangles[:,:,1].min(1)<posterior_y)
       &np.all(triangles.max(1)>=box[0]-.5,axis=1)
       &np.all(triangles.min(1)<=box[1]+.5,axis=1))
    selected=triangles[mask]
    if not len(selected):raise ValueError('Posterior collision ROI contains no triangles')
    samples=np.concatenate([selected,selected.mean(1)[:,None,:],(selected+np.roll(selected,-1,axis=1))/2],axis=1).reshape(-1,3)
    samples,inverse=np.unique(samples,axis=0,return_inverse=True)
    distance,inside=_RAW_DISTANCE_INSIDE(other,samples)
    zone=boundary_zone(surface.vertices,other.vertices,samples)
    raw_ids,true_all,boundary_ids,evidence=_classify_positive(other,samples,distance,inside,zone['boundary_zone_mm'])
    ids=np.flatnonzero(inside&(distance>tolerance))
    witness=raw_ids[np.argsort(distance[raw_ids])[::-1][:64]]
    true_ids=np.intersect1d(witness,true_all)
    area=trimesh.triangles.area(selected);sample_inside=inside[inverse].reshape(len(selected),7)
    beyond=(inside&(distance>tolerance))[inverse].reshape(len(selected),7)
    whole_posterior=surface.area_faces[surface.triangles[:,:,1].min(1)<posterior_y].sum()
    flagged=sample_inside.any(1);centroid_area=float(area[sample_inside[:,3]].sum());support_area=float(area[flagged].sum());total_area=float(area.sum())
    result={'posterior_y_limit_ras_mm':float(posterior_y),'source_triangles':int(mask.sum()),'sample_count':len(samples),
      'sample_pattern':'all ROI triangle vertices, centroids, and three edge midpoints; exact duplicate points removed',
      'VTK_inside_beyond_tolerance_count':len(ids),'VTK_inside_raw_count':len(raw_ids),
      'VTK_maximum_raw_intrusion_mm':float(distance[raw_ids].max()) if len(raw_ids) else 0.,
      'independent_deep_candidate_samples':len(witness),'independent_confirmed_inside_samples':len(true_ids),
      'independent_all_positive_confirmed_inside_samples':len(true_all),
      'maximum_confirmed_intrusion_mm':float(distance[true_all].max()) if len(true_all) else 0.,
      'minimum_sample_surface_distance_mm':float(distance.min()),'distance_tolerance_mm':float(tolerance),
      'passed':not np.any(distance[true_all]>tolerance),'ROI_surface_area_mm2':total_area,
      'entire_posterior_surface_area_mm2':float(whole_posterior),'triangles_with_any_inside_sample':int(flagged.sum()),
      'triangles_with_sample_beyond_tolerance':int(beyond.any(1).sum()),'any_inside_sample_triangle_support_area_mm2':support_area,
      'any_inside_sample_triangle_support_fraction_of_ROI':support_area/total_area,
      'centroid_inside_area_quadrature_mm2':centroid_area,'centroid_inside_area_fraction_of_ROI':centroid_area/total_area,
      'centroid_inside_area_fraction_of_posterior_surface':centroid_area/float(whole_posterior),
      'area_estimate_scope':'sampled triangle support and one-centroid-per-triangle quadrature; not exact triangle/solid clipped intersection area',
      'arithmetic_boundary':{**zone,'on_boundary_unconfirmed_count':len(boundary_ids),'raw_positive_per_point_evidence':evidence,
        'original_physical_tolerance_unchanged':True,'classification_rule_changed_only_at_serialized_boundary':True}}
    if len(true_all):result['deepest_confirmed_witness_ras_mm']=samples[true_all[np.argmax(distance[true_all])]].tolist()
    return result

def normalized_distance_inside(mesh,points,chunk=512):
    """Same distances; parity-only on-boundary repair for old direct-query caller.

    Bone-stop code already excludes distance<=1e-7 for physical witnesses.
    Distances are never set to zero and confirmed true-inside values unchanged.
    Every changed inside flag has independent parity+triangle-distance evidence.
    """
    points=np.asarray(points,float);distance,inside=_RAW_DISTANCE_INSIDE(mesh,points,chunk)
    zone=boundary_zone(mesh.vertices,points)
    candidates=np.flatnonzero(inside&(distance>0)&(distance<=zone['boundary_zone_mm']))
    if len(candidates):
        subset_inside=inside[candidates];subset_distance=distance[candidates]
        raw,true,boundary,evidence=_classify_positive(mesh,points[candidates],subset_distance,subset_inside,zone['boundary_zone_mm'])
        actual=candidates[boundary]
        for point_record in evidence:point_record['sample_index']=int(candidates[point_record['sample_index']])
        if len(actual):
            inside=inside.copy();inside[actual]=False
            QUERY_LOG.append({**zone,'raw_positive_near_boundary_count':len(candidates),'on_boundary_inside_flags_changed':len(actual),
              'sample_indices':actual.tolist(),'point_evidence':evidence,'distance_values_unchanged':True,'confirmed_inside_flags_unchanged':True})
    return distance,inside

def install():
    """Patch only this fresh process; no frozen module source edits on disk."""
    _original_module._direction_collision=_direction_collision
    if 'rom106_research.facet_rebuild._direction_collision' not in _INSTALLED:_INSTALLED.append('rom106_research.facet_rebuild._direction_collision')
    for name,module in tuple(sys.modules.items()):
        if module is None or module is sys.modules[__name__]:continue
        for attribute,value in tuple(vars(module).items()):
            if value is _ORIGINAL_DIRECTION_COLLISION:
                setattr(module,attribute,_direction_collision);key=name+'.'+attribute
                if key not in _INSTALLED:_INSTALLED.append(key)
        if name.endswith('bone_stop_feasibility') and getattr(module,'distance_inside',None) in (_RAW_DISTANCE_INSIDE,normalized_distance_inside):
            module.distance_inside=normalized_distance_inside;key=name+'.distance_inside (parity-only boundary classification; distances retained)'
            if key not in _INSTALLED:_INSTALLED.append(key)
    return policy()
