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
from .common import require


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


def reconstruct(clean,affine,cfg):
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
    processed=ndimage.binary_closing(filled,structure=kernel) if radius>0 else filled.copy()
    prepared=from_mask(processed,affine,origin)
    morphology_skipped=prepared.euler_number!=exterior.euler_number
    if morphology_skipped:
        # A closing operation can create a bridge/tunnel between nearby bone
        # processes. Keep the original topology rather than silently accepting it.
        prepared=exterior.copy()
    before=int(cfg.get('sinc_iterations_before',40));after=int(cfg.get('sinc_iterations_after',20))
    band=float(cfg.get('sinc_pass_band',.01));keep=float(cfg.get('keep_face_fraction',.4))
    require(before>=2 and after>=2 and 0<band<=2 and 0<keep<=1,'Invalid smoothing or reduction configuration')
    p=polydata(prepared).smooth_taubin(n_iter=before,pass_band=band,normalize_coordinates=True)
    # Explicit VTK reduction avoids the old positional trimesh API mismatch.
    p=p.decimate_pro(1-keep,preserve_topology=True,splitting=False,boundary_vertex_deletion=False)
    p=p.smooth_taubin(n_iter=after,pass_band=band,normalize_coordinates=True)
    mesh=trimesh.Trimesh(p.points,p.faces.reshape(-1,4)[:,1:],process=True);mesh.fix_normals()
    require(mesh.is_volume and mesh.body_count==1,'Processed surface must be one closed oriented solid')
    require(mesh.euler_number==prepared.euler_number,'Smoothing/reduction changed surface topology')
    deviation=sampled_deviation(exterior,mesh)
    change=mesh.volume/raw.volume-1
    require(abs(change)<cfg.get('max_volume_change',.05),f'Surface reconstruction volume drift {change:.4%} exceeds tolerance')
    require(deviation['max_mm']<cfg.get('max_smooth_displacement_mm',2.),f'Surface reconstruction sampled deviation {deviation["max_mm"]:.4f} mm exceeds tolerance')
    report={'pipeline':'project morphology/smooth/reduce/smooth sequence with windowed-sinc',
            'settings':{'closing_radius_mm':radius,'fill_internal_holes':True,'sinc_iterations_before':before,
                        'sinc_iterations_after':after,'sinc_pass_band':band,'keep_face_fraction':keep},
            'raw_volume_mm3':raw.volume,'morphology_volume_mm3':prepared.volume,'volume_mm3':mesh.volume,
            'filled_interior_voxels':int(np.count_nonzero(filled&~crop)),
            'surface_deviation_reference':'outer surface after explicit enclosed-hole filling',
            'signed_volume_change_fraction':change,'volume_change_fraction':abs(change),
            'raw_faces':len(raw.faces),'surface_faces':len(mesh.faces),'surface_deviation':deviation,
            'raw_euler_number':raw.euler_number,'euler_number':mesh.euler_number,
            'morphology_skipped_for_topology':morphology_skipped,
            'morphology_topology_changed':prepared.euler_number!=raw.euler_number,
            'watertight':mesh.is_watertight,'connected_bodies':mesh.body_count}
    return mesh,report
