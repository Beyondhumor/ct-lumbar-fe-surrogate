"""Sample actual exported tissue solids for penetration into adjacent bones."""
from pathlib import Path
import numpy as np
import trimesh
import pyvista as pv
import vtk
from vtk.util.numpy_support import vtk_to_numpy
from .common import require,write_json
from .surface import polydata
from .meshing import step_surface


def bone_intrusion(skin,bones,levels,limit_mm=.5):
    points=np.vstack([skin.vertices,skin.triangles_center]);checks=[]
    for level in levels:
        bone=bones[level]['mesh']
        enclosed=vtk.vtkSelectEnclosedPoints();enclosed.SetInputData(pv.PolyData(points))
        enclosed.SetSurfaceData(polydata(bone));enclosed.SetTolerance(1e-6)
        enclosed.CheckSurfaceOn();enclosed.Update()
        inside=vtk_to_numpy(enclosed.GetOutput().GetPointData().GetArray('SelectedPoints')).astype(bool)
        ids=np.flatnonzero(inside)
        distance=np.concatenate([trimesh.proximity.closest_point(bone,points[ids[i:i+1024]])[1]
            for i in range(0,len(ids),1024)]) if len(ids) else np.array([])
        deep=ids[distance>=limit_mm]
        confirmed=bone.contains(points[deep]) if len(deep) else np.array([],dtype=bool)
        worst=ids[np.argsort(distance)[-8:][::-1]] if len(ids) else np.array([],dtype=int)
        maximum=float(distance.max()) if len(ids) else 0.
        checks.append({'bone':level,'all_surface_samples':len(points),'inside_samples':len(ids),
            'max_inside_nearest_depth_mm':maximum,'deep_samples':len(deep),
            'deep_samples_confirmed_trimesh':int(confirmed.sum()),
            'classification_agrees_for_deep_samples':bool(confirmed.all()),
            'worst_inside_xyz_mm':points[worst].tolist(),'limit_mm':limit_mm,
            'passed':maximum<limit_mm})
    return {'method':'all actual STEP-surface vertices and triangle centroids; VTK enclosed points, nearest bone triangles; all deep candidates independently checked by trimesh.contains; sampled, not exact solid Boolean',
            'checks':checks,'passed':all(c['passed'] for c in checks)}


def verify_tissues(items,disc,bones,folder):
    """Return checked metadata, retaining rejected candidate surfaces/reports."""
    folder=Path(folder);previews=folder/'checked_surfaces';previews.mkdir(parents=True,exist_ok=True)
    checked=[];reports=[]
    for item in items:
        verification={};skin,volume=step_surface(item['step'],item['volume_mm3'],verification)
        require(abs(volume/item['volume_mm3']-1)<.001,item['name']+'：STEP与原实体体积不一致。')
        require(skin.is_volume and skin.body_count==1,item['name']+'：实际STEP表面必须闭合、单实体且正体积。')
        preview=previews/(item['name']+'.stl');skin.export(preview)
        quality=bone_intrusion(skin,bones,[disc['lower'],disc['upper']])
        record={'part':item['name'],**quality};reports.append(record)
        write_json(folder/'cad_bone_quality.json',{'parts':reports,'passed':all(r['passed'] for r in reports)})
        checked.append(dict(item,checked_preview_stl=str(preview.resolve()),watertight=True,
            step_volume_mm3=volume,step_volume_check=verification,cad_bone_intrusion=quality))
    failures=[r['part'] for r in reports if not r['passed']]
    require(not failures,'实际CAD实体穿入骨面超过0.5 mm：'+', '.join(failures)+'；请检查候选目录cad_bone_quality.json。')
    return checked
