"""Lossless numeric model storage without pickle execution; coordinates are mm."""
from pathlib import Path
import json
import numpy as np

def save_model(model,folder):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True);arrays={}
    def enc(v):
        if isinstance(v,np.ndarray):
            if v.dtype.hasobject:raise TypeError('Object arrays are forbidden')
            key=f'a{len(arrays):06d}';arrays[key]=v;return {'$array':key}
        if isinstance(v,np.generic):return enc(v.item())
        if isinstance(v,dict):return {'$dict':[[enc(k),enc(x)] for k,x in v.items()]}
        if isinstance(v,(tuple,list,set)):return {'$'+type(v).__name__:[enc(x) for x in v]}
        if isinstance(v,Path):return {'$path':str(v)}
        if v is None or isinstance(v,(str,int,float,bool)):return v
        raise TypeError(f'Unsupported model value {type(v)}')
    tree=enc(model)
    np.savez_compressed(folder/'arrays.npz',**arrays)
    (folder/'model.json').write_text(json.dumps({'format':'lumbar-model-v1','units':'mm, N, MPa, radians internally','tree':tree},ensure_ascii=False,allow_nan=False),encoding='utf8')

def load_model(folder):
    folder=Path(folder);meta=json.loads((folder/'model.json').read_text(encoding='utf8'))
    if meta['format']!='lumbar-model-v1':raise ValueError('Unknown format')
    with np.load(folder/'arrays.npz',allow_pickle=False) as archive:
        def dec(v):
            if not isinstance(v,dict):return v
            if '$array' in v:return archive[v['$array']].copy()
            if '$dict' in v:return {dec(k):dec(x) for k,x in v['$dict']}
            if '$path' in v:return Path(v['$path'])
            for name,constructor in (('list',list),('tuple',tuple),('set',set)):
                if '$'+name in v:return constructor(dec(x) for x in v['$'+name])
            raise ValueError('Invalid model encoding')
        return dec(meta['tree'])

def export_mesh(model,path):
    """Tet10 visualization; connectors and rigid boundaries remain in model.json."""
    import meshio
    conn=model.get('quadratic_cells',model['cells'])
    meshio.write(str(path),meshio.Mesh(model['points']+model['ras_origin_mm'],
      [('tetra10' if conn.shape[1]==10 else 'tetra',conn)],
      cell_data={'tissue_role':[np.asarray(model.get('tissue_roles',model['materials']))]}))
