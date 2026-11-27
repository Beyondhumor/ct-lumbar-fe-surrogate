"""Morphology -> smoothing -> topology-preserving reduction -> smoothing.

Adapted from the processing sequence in the user's 全自动建模.py and
全自动后处理.py. VTK windowed-sinc replaces their shrinking alternating
Laplacian passes; morphology uses millimetres and the full image metric.
"""
import numpy as np
import nibabel as nib
import trimesh
from scipy import ndimage
from skimage.measure import marching_cubes
from .common import require, write_json


def physical_ball(affine, radius):
    basis=np.asarray(affine)[:3,:3]
    # Inverse metric gives a conservative voxel bounding box even with shear.
    half=np.ceil(radius*np.linalg.norm(np.linalg.inv(basis),axis=1)).astype(int)
    grid=np.stack(np.meshgrid(*[np.arange(-h,h+1) for h in half],indexing='ij'),axis=-1)
    return np.sum((grid@basis.T)**2,axis=-1)<=radius**2+1e-12


def polydata(mesh):
    import pyvista as pv
    return pv.PolyData(mesh.vertices,np.column_stack([np.full(len(mesh.faces),3),mesh.faces]).ravel())


def from_mask(mask, affine, origin):
    v,f,_,_=marching_cubes(mask.astype(np.uint8),.5,allow_degenerate=False)
    mesh=trimesh.Trimesh(nib.affines.apply_affine(affine,v+origin),f,process=True)
    mesh.fix_normals()
    return mesh


def sampled_deviation(first,second):
    """Symmetric point-to-triangle distances: ALL vertices and face centroids.

    This is a sampled surface deviation, not an exact Hausdorff distance and
    not nearest-vertex displacement (vertex indexing changes after reduction).
    """
    import pyvista as pv
    arrays=[]
    for source,target in [(first,second),(second,first)]:
        points=np.vstack([source.vertices,source.triangles_center])
        distances=pv.PolyData(points).compute_implicit_distance(polydata(target))['implicit_distance']
        arrays.append(np.abs(np.asarray(distances)))
    d=np.concatenate(arrays)
    return {'method':'bidirectional all vertices and triangle centroids to triangles; sampled, not exact Hausdorff',
            'sample_count':len(d),'mean_mm':d.mean(),'p95_mm':np.percentile(d,95),'p99_mm':np.percentile(d,99),'max_mm':d.max()}


def surface_state(mesh):
    counts=np.bincount(mesh.edges_unique_inverse)
    return {'watertight':bool(mesh.is_watertight),'oriented_volume':bool(mesh.is_volume),
            'connected_bodies':int(mesh.body_count),'euler_number':int(mesh.euler_number),
            'nonmanifold_or_boundary_edges':int(np.count_nonzero(counts!=2)),
            'surface_faces':len(mesh.faces),'volume_mm3':float(mesh.volume)}


def valid_surface(mesh,reference):
    return (np.isfinite(mesh.vertices).all() and mesh.is_volume and mesh.body_count==1
            and mesh.euler_number==reference.euler_number)


def as_mesh(p):
    mesh=trimesh.Trimesh(p.points,p.faces.reshape(-1,4)[:,1:],process=True)
    mesh.fix_normals()
    return mesh


def reconstruct(clean,affine,cfg,diagnostics_path=None):
    import pyvista as pv
    radius=float(cfg.get('closing_radius_mm',1.0))
    require(0<=radius<=5,'Surface closing radius must be in [0,5] mm')
    kernel=physical_ball(affine,radius)
    pad=max(kernel.shape)//2+2
    vox=np.argwhere(clean);lo=vox.min(0);hi=vox.max(0)+1
    crop=np.pad(clean[tuple(slice(a,b) for a,b in zip(lo,hi))],pad)
    origin=lo-pad
    raw=from_mask(crop,affine,origin)
    filled=ndimage.binary_fill_holes(crop)
    # Hole filling is an explicit volume-interior operation. Its removal of an
    # enclosed void must not be mistaken for a change to the outer bone surface.
    exterior=from_mask(filled,affine,origin)
    require(exterior.is_volume and exterior.body_count==1,'Filled mask must have one closed outer surface')
    before=int(cfg.get('sinc_iterations_before',40));after=int(cfg.get('sinc_iterations_after',20))
    band=float(cfg.get('sinc_pass_band',.01));keep=float(cfg.get('keep_face_fraction',.4))
    require(before>=2 and after>=2 and 0<band<=2 and 0<keep<=1,'Invalid smoothing or reduction configuration')
    max_volume=float(cfg.get('max_volume_change',.05))
    max_deviation=float(cfg.get('max_smooth_displacement_mm',2.))
    require(max_volume>0 and max_deviation>0,'Surface quality limits must be positive')
    processed=ndimage.binary_closing(filled,structure=kernel) if radius>0 else filled.copy()
    closed=from_mask(processed,affine,origin)
    morphology_topology_rejected=not valid_surface(closed,exterior)
    morphology={'requested_radius_mm':radius,'state':surface_state(closed),
                'changed_voxels':int(np.count_nonzero(processed!=filled)),
                'rejected_at':'topology' if morphology_topology_rejected else None}
    candidates=[]
    if not morphology_topology_rejected:
        # Equal genus is insufficient: a closing can fill a long narrow notch
        # without changing Euler number. CT25/26 L5 lost 2.50/2.003 mm locally
        # before any smoothing. Varying smoothing cannot restore that anatomy.
        closing_deviation=sampled_deviation(exterior,closed)
        closing_change=closed.volume/raw.volume-1
        morphology.update(surface_deviation=closing_deviation,
                          signed_volume_change_fraction=closing_change)
        if not (np.isfinite(closing_change) and abs(closing_change)<max_volume):
            morphology['rejected_at']='volume_change'
        elif not (np.isfinite(closing_deviation['max_mm']) and closing_deviation['max_mm']<max_deviation):
            morphology['rejected_at']='surface_deviation'
        else:
            candidates.append((radius,closed))
    # Keep every process and the original outer surface. If closing consumes
    # the displacement budget, omit that optional operation, not the quality
    # check. Also retry without closing if a combined smooth/reduce pass fails.
    if morphology['changed_voxels'] or not candidates:
        candidates.append((0.,exterior.copy()))
    # VTK preserve_topology is an algorithm option, not a verified guarantee:
    # case 28 L5 creates a four-face edge during reduction. Never repair this
    # by deleting a process or by accepting an open surface. Retry with the
    # unreduced mesh; if displacement fails, use a higher (milder) sinc band.
    diagnostics={'status':'processing','reference':surface_state(exterior),
                 'morphology':morphology,'prepared':surface_state(candidates[0][1]),'attempts':[]}
    def record():
        if diagnostics_path is not None:write_json(diagnostics_path,diagnostics)
    record()
    bands=list(dict.fromkeys([band,min(2.,max(band,.05)),min(2.,max(band,.2)),min(2.,max(band,.8))]))
    accepted=False
    for trial_radius,prepared in candidates:
        for trial_band in bands:
            smoothed=polydata(prepared).smooth_taubin(n_iter=before,pass_band=trial_band,normalize_coordinates=True)
            for trial_keep in dict.fromkeys([keep,1.]):
                attempt={'closing_radius_mm':trial_radius,'sinc_pass_band':trial_band,
                         'keep_face_fraction':trial_keep,'stages':{}}
                diagnostics['attempts'].append(attempt)
                p=smoothed.copy()
                current=as_mesh(p);attempt['stages']['smoothing_before']=surface_state(current)
                if not valid_surface(current,prepared):
                    attempt['rejected_at']='smoothing_before';record();break
                if trial_keep<1:
                    p=p.decimate_pro(1-trial_keep,preserve_topology=True,splitting=False,boundary_vertex_deletion=False)
                current=as_mesh(p);attempt['stages']['reduction']=surface_state(current)
                if not valid_surface(current,prepared):
                    attempt['rejected_at']='reduction';record();continue
                p=p.smooth_taubin(n_iter=after,pass_band=trial_band,normalize_coordinates=True)
                mesh=as_mesh(p);attempt['stages']['smoothing_after']=surface_state(mesh)
                if not valid_surface(mesh,prepared):
                    attempt['rejected_at']='smoothing_after';record();continue
                deviation=sampled_deviation(exterior,mesh);change=mesh.volume/raw.volume-1
                attempt.update(surface_deviation=deviation,signed_volume_change_fraction=change)
                if not (np.isfinite(change) and abs(change)<max_volume):
                    attempt['rejected_at']='volume_change';record();continue
                if not (np.isfinite(deviation['max_mm']) and deviation['max_mm']<max_deviation):
                    attempt['rejected_at']='surface_deviation';record();continue
                attempt['accepted']=True;accepted=True;record();break
            if accepted:break
        if accepted:break
    diagnostics['prepared']=surface_state(prepared)
    diagnostics['status']='passed' if accepted else 'failed';record()
    require(accepted,'骨面处理所有候选均未通过闭合、拓扑、体积或位移检查；请查看该骨骼的 surface_diagnostics.json。')
    report={'pipeline':'project morphology/smooth/reduce/smooth sequence with windowed-sinc',
            'settings':{'closing_radius_mm':trial_radius,'fill_internal_holes':True,'sinc_iterations_before':before,
                        'sinc_iterations_after':after,'sinc_pass_band':trial_band,'keep_face_fraction':trial_keep},
            'requested_settings':{'closing_radius_mm':radius,'sinc_pass_band':band,'keep_face_fraction':keep},
            'adaptive_fallback_used':len(diagnostics['attempts'])>1 or trial_radius!=radius,
            'morphology_diagnostics':morphology,
            'processing_attempts':diagnostics['attempts'],
            'raw_volume_mm3':raw.volume,'morphology_volume_mm3':prepared.volume,'volume_mm3':mesh.volume,
            'filled_interior_voxels':int(np.count_nonzero(filled&~crop)),
            'surface_deviation_reference':'outer surface after explicit enclosed-hole filling',
            'signed_volume_change_fraction':change,'volume_change_fraction':abs(change),
            'raw_faces':len(raw.faces),'surface_faces':len(mesh.faces),'surface_deviation':deviation,
            'raw_euler_number':raw.euler_number,'euler_number':mesh.euler_number,
            'morphology_skipped_for_topology':morphology_topology_rejected,
            'morphology_skipped_for_quality':morphology['rejected_at'] in ('volume_change','surface_deviation'),
            'morphology_topology_changed':prepared.euler_number!=raw.euler_number,
            'watertight':mesh.is_watertight,'connected_bodies':mesh.body_count}
    return mesh,report
