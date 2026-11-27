"""Small local intersection repair; never joins vertebrae or removes components."""
from pathlib import Path
import sys,numpy as np,trimesh
from .surface import sampled_deviation
from .common import require


def local_intersection_repair(surface):
    # The isolated optional wheel is shipped beside the program, not installed
    # over the user's Python environment.
    directory=Path(__file__).resolve().parents[1]/'.deps'
    if str(directory) not in sys.path:sys.path.insert(0,str(directory))
    import pymeshfix
    tool=pymeshfix.MeshFix(np.array(surface.vertices),np.array(surface.faces,dtype=np.int32),verbose=False)
    tool.repair(joincomp=False,remove_smallest_components=False)
    result=trimesh.Trimesh(tool.points,tool.faces,process=True);result.fix_normals()
    deviation=sampled_deviation(surface,result);change=abs(result.volume/surface.volume-1)
    require(result.is_volume and result.body_count==1,'Local repair must remain one closed solid')
    require(result.euler_number==surface.euler_number,'Local repair changed topology; anatomical review required')
    require(change<.01 and deviation['p95_mm']<.05 and deviation['max_mm']<.25,'Local repair exceeded geometric safeguards')
    return result,{'method':'MeshFix local intersection removal; no component joining or component deletion',
                   'volume_change_fraction':change,'sampled_deviation':deviation,
                   'original_euler':surface.euler_number,'repaired_euler':result.euler_number}
