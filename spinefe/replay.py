"""Explicit solver retry using generated mesh artifacts, without hidden geometry caching."""
from pathlib import Path
import json
import numpy as np
from datetime import datetime
from .ansys import export,solve
from .common import write_json


def solve_saved(folder,timeout=3600):
    folder=Path(folder).resolve();manifest=json.loads((folder/'run.json').read_text(encoding='utf-8'));cfg=manifest['config']
    a=np.load(folder/'mesh'/'mesh.npz')
    report=json.loads((folder/'mesh'/'quality.json').read_text(encoding='utf-8'))
    model={k:a[k] for k in a.files};model['region_info']={int(k):v for k,v in report['regions'].items()};model['element']=report['element']
    model['ligaments']=json.loads((folder/'mesh'/'ligaments.json').read_text(encoding='utf-8'))
    manifest['status']='running';manifest['stages']['solve']='running'
    write_json(folder/'run.json',manifest)
    try:
        export(model,cfg,folder/'ansys')
        summary=solve(model,cfg,folder/'ansys',timeout)
    except BaseException as e:
        manifest['status']='failed';manifest['stages']['solve']='failed';manifest['error']=str(e)
        write_json(folder/'run.json',manifest)
        raise
    manifest['stages']['solve']='passed';manifest['status']='completed';manifest.pop('error',None)
    manifest['research_ready']=False
    if (folder/'failure.txt').exists():(folder/'failure.txt').replace(folder/'previous_solver_failure.txt')
    manifest['solver_replayed_explicitly']=True
    manifest['completed_local']=datetime.now().isoformat()
    write_json(folder/'run.json',manifest)
    return summary
