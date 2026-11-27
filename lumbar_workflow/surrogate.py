"""Dataset generation and fixed Ridge patient-disjoint baseline."""
from pathlib import Path
import json
import numpy as np
from .api import backend,encode
from .model_io import load_model

def generate_parent(atlas,output,limit=None):
    pb=backend();out=Path(output);out.mkdir(parents=True,exist_ok=False)
    # Keep the original 92-head parent dataset schema; regional endpoints belong
    # to the paired-model verification, whose output schema has 116 heads.
    pb.fe.output_rows=pb.fe.output_rows_original
    pb.fe.HERE=out;pb.fe.SEED=load_model(atlas)
    design=pb.fe.plan()
    entries=design['entries'] if limit is None else design['entries'][:limit]
    for entry in entries:
        key,status=pb.fe.run(entry)
        if status!='ok':raise RuntimeError(f'{key}: {status}; inspect saved failure record')
        print(key,status,flush=True)

def ridge_lopo(labels,output):
    """Evaluate against parent-FE labels; CT-reference error is a separate endpoint."""
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import Ridge
    import joblib
    rows=[json.loads(p.read_text(encoding='utf8')) for p in sorted(Path(labels).glob('*.json'))]
    rows=[r for r in rows if r.get('status','ok')=='ok']
    if not rows:raise ValueError('No successful labels')
    if not all('case' in r and 'features' in r and len(r['features'])==67 for r in rows):
        raise ValueError('Landmark labels require case, 67 features and outputs')
    groups=np.array([r['case'] for r in rows]);heads=sorted(rows[0]['outputs'])
    if len(set(groups))<3:raise ValueError('Need at least three independent anatomies')
    x=np.array([r['features'] for r in rows]);y=np.array([[r['outputs'][k] for k in heads] for r in rows]);folds=[]
    out=Path(output);out.mkdir(parents=True,exist_ok=False)
    for group in sorted(set(groups)):
        train=groups!=group;test=~train
        model=make_pipeline(StandardScaler(),Ridge(alpha=1.));model.fit(x[train],y[train])
        prediction=model.predict(x[test]);err=abs(prediction-y[test])
        folds.append({'case':str(group),'n_train':int(train.sum()),'n_test':int(test.sum()),'MAE_by_output':dict(zip(heads,err.mean(0).tolist()))})
    final=make_pipeline(StandardScaler(),Ridge(alpha=1.));final.fit(x,y)
    joblib.dump({'model':final,'heads':heads,'schema':'landmark67','n_fit':len(rows),'note':'All-data deployment refit; use held-out folds for accuracy, not fit residuals.'},out/'ridge_refit.joblib',compress=3)
    (out/'lopo.json').write_text(json.dumps({'evaluation_target':'parent FE labels, not independent CT references','folds':folds},indent=2,allow_nan=False),encoding='utf8')
    print('Patient-disjoint Ridge evaluation:',len(folds),'folds')
