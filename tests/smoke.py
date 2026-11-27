"""Run from the repository root: python tests/smoke.py."""
import sys,tempfile,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from lumbar_workflow.synthetic import run
with tempfile.TemporaryDirectory() as work:
    out=Path(work)/'demo'
    run(out)
    result=json.loads((out/'outputs.json').read_text())
    assert result['synthetic_only'] and len(result['outputs'])==116
print('PASS: analytic geometry -> model IO -> mesh -> actual T10 FE')
