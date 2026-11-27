"""All-point VTK triangle distance and enclosed-point classifier.

This is a geometry backend only. It does not decimate, mesh a volume, alter a
surface, subsample a quality gate, or change any distance/containment threshold.
Independent Trimesh checks are exposed separately because classification of
points lying exactly on a triangle surface has no stable inside/outside answer.
"""
import time
import numpy as np
import trimesh
import pyvista as pv
import vtk
from vtk.util.numpy_support import vtk_to_numpy


def distance_inside(mesh,points,chunk=512):
    """Return exact triangle distances + VTK parity inside for EVERY input point.

    ``chunk`` is retained for compatibility and is deliberately unused: both
    kernels process all points in compiled code. Source arrays are not mutated.
    Existing caller gates (e.g. all inside AND minimum distance > .5mm) remain
    necessary. This samples triangle geometry and is not an exact solid Boolean.
    """
    if not (mesh.is_volume and mesh.body_count==1 and mesh.is_winding_consistent):
        raise ValueError('Distance/inside reference must be one closed oriented positive solid')
    points=np.ascontiguousarray(points,dtype=np.float64)
    if points.ndim!=2 or points.shape[1]!=3 or not np.isfinite(points).all():
        raise ValueError('Distance/inside samples must be finite Nx3 coordinates')
    if not len(points):return np.empty(0,dtype=float),np.empty(0,dtype=bool)
    surface=pv.PolyData(np.ascontiguousarray(mesh.vertices,dtype=np.float64),
        np.column_stack([np.full(len(mesh.faces),3,dtype=np.int64),mesh.faces]).ravel())
    samples=pv.PolyData(points)
    evaluated=samples.compute_implicit_distance(surface,inplace=False)
    distance=np.abs(np.asarray(evaluated['implicit_distance'],dtype=np.float64)).copy()
    enclosed=vtk.vtkSelectEnclosedPoints()
    enclosed.SetInputData(samples);enclosed.SetSurfaceData(surface)
    enclosed.SetTolerance(1e-9);enclosed.CheckSurfaceOn();enclosed.Update()
    selected=enclosed.GetOutput().GetPointData().GetArray('SelectedPoints')
    if selected is None:raise ValueError('VTK enclosed-point classification did not return every sample')
    inside=np.asarray(vtk_to_numpy(selected),dtype=bool).copy()
    if len(distance)!=len(points) or len(inside)!=len(points) or not np.isfinite(distance).all():
        raise ValueError('VTK geometry kernel lost or invalidated sample points')
    return distance,inside


def verify_against_trimesh(mesh,points,distance,inside,count=192):
    """Deterministic independent Trimesh subset; never replaces all-point gate."""
    points=np.asarray(points,dtype=float)
    ids=np.unique(np.linspace(0,len(points)-1,min(int(count),len(points)),dtype=int))
    start=time.perf_counter()
    expected_distance=trimesh.proximity.closest_point(mesh,points[ids])[1]
    expected_inside=mesh.contains(points[ids])
    difference=np.abs(np.asarray(distance)[ids]-expected_distance)
    report={'count':len(ids),'sample_indices':ids.tolist(),
        'distance_max_absolute_difference_mm':float(difference.max()) if len(ids) else 0.,
        'distance_max_difference_limit_mm':1e-8,
        'inside_mismatch_count':int(np.count_nonzero(np.asarray(inside)[ids]!=expected_inside)),
        'reference_wall_seconds':time.perf_counter()-start,
        'reference_method':'independent trimesh.proximity.closest_point and trimesh.contains on deterministic evenly spaced indices'}
    if report['distance_max_absolute_difference_mm']>=1e-8 or report['inside_mismatch_count']:
        raise ValueError('VTK and independent Trimesh subset disagree: '+str(report))
    report['passed']=True
    return report
