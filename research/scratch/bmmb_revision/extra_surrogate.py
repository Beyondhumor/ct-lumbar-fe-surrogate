from pathlib import Path
import sys,os,json
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
R=Path(__file__).resolve().parent;BASE=R.parents[1]
sys.path[:0]=[str(BASE),str(R.parent/'cmpb_submission_revision')]
import recompute as rc
from inverse13_demo import encode,full_predictions,material_values
import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from scipy.stats import qmc

records,x,y,heads,cases,inputs=rc.ca.load_surrogate_data();mask=rc.ca.baseline_mask(records,inputs)
metrics=[m[0] for m in rc.ca.METRICS];baseline=[]
for case in rc.ca.APPROVED:
 tr=np.flatnonzero(cases!=case);te=np.flatnonzero((cases==case)&mask)
 assert len(te)==1
 p=make_pipeline(StandardScaler(),Ridge(alpha=1.0));p.fit(x[tr],y[tr]);v=p.predict(x[te])[0]
 for m in metrics:
  ids=[i for i,k in enumerate(heads) if '/study_' in k and '/study_summary/' not in k and k.endswith('/'+m)]
  vv=v[ids]
  if m in rc.ca.NONNEGATIVE:vv=np.maximum(vv,0)
  truth=np.array([rc.PAIRED[case]['own_ct'][heads[i]] for i in ids])
  baseline.append(dict(case=case,metric=m,MAE=float(abs(vv-truth).mean())))
print('Ridge baseline ready',flush=True)
# Reproduce the known-anatomy protocol used for published uncertainty results.
train=[];valid=[]
for case in rc.ca.APPROVED:
 ids=np.flatnonzero(cases==case).tolist();b=next(i for i in ids if mask[i]);v=next(i for i in ids if i!=b)
 valid.append(v);train.extend(i for i in ids if i not in (b,v))
selected,candidates=rc.ca.fit_select(x[train],y[train],x[valid],y[valid]);models={}
for name in sorted(set(selected)):
 model=candidates[name];model.fit(x[train+valid],y[train+valid]);models[name]=model
rows=[];n=8192
for j,case in enumerate(('P11','P22','P19')):
 vals=rc.PAIRED[case]['inputs'];profile=rc.PAIRED[case]['landmarks']
 u=.8+.4*qmc.Sobol(8,scramble=True,seed=261126+j).random_base2(13);A=u[:,:4];B=u[:,4:]
 ids=[heads.index(f'L4_L5/study_summary/{m}') for m in ('np_mean_compression_mpa','posterior_bulge_mm')]
 def predict(f):return full_predictions(np.array([encode(profile,material_values(vals,a)) for a in f]),selected,models,heads)[:,ids]
 a=predict(A);b=predict(B);center=np.vstack([a,b]).mean(0);variance=np.var(np.vstack([a,b]),axis=0,ddof=1)
 for i,key in enumerate(('AF_E34','AF_E45','NP_E34','NP_E45')):
  ab=A.copy();ab[:,i]=B[:,i];z=predict(ab)
  first=np.mean((b-center)*(z-a),axis=0)/variance;total=.5*np.mean((a-z)**2,axis=0)/variance
  for k,m in enumerate(('np_mean_compression_mpa','posterior_bulge_mm')):rows.append(dict(case=case,level='L4_L5',metric=m,input=key,S1=float(first[k]),ST=float(total[k])))
 print('Sobol',case,flush=True)
(R/'surrogate_additions.json').write_text(json.dumps(dict(ridge_protocol='fixed alpha=1, training-fold standardization; 13 patient-disjoint folds; baseline states compared with CT references',ridge=baseline,ridge_median={m:float(np.median([r['MAE'] for r in baseline if r['metric']==m])) for m in metrics},sobol_protocol='Known-anatomy surrogate; independent Uniform(0.8,1.2) multipliers; scrambled Sobol A/B matrices, N=8192; first-order Saltelli and total-order Jansen estimates; no clipping of indices',sobol=rows),indent=2,allow_nan=False))
