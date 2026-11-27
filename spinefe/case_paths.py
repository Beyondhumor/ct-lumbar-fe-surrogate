"""Resolve the explicitly selected, immutable geometry/mesh revision."""
from pathlib import Path
import json


def current(root,kind):
    root=Path(root).resolve();status=root/('cad_status.json' if kind=='model' else 'mesh_status.json')
    data=json.loads(status.read_text(encoding='utf-8')) if status.is_file() else {}
    path=(root/data.get(kind+'_directory',kind)).resolve()
    if not path.is_relative_to(root):raise ValueError('Case revision path escaped its case directory')
    return path
