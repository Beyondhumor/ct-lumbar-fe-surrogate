import sys,pickle,time
from pathlib import Path
import numpy as np
from t10_solver import disc,fields

root=Path.cwd().parent
sys.path.insert(0,str(root/'paired_CT13_20261118'))
import paired_study as s
case=root/'paired_CT13_20261118/cases/P11/dhi_reference'
m=pickle.load((case/'research_model.pkl').open('rb'))
q=np.array(s.no_cl.read(case/'results/rom_flexion/reduced_solution.json')['q12'])
u=np.loadtxt(case/'results/rom_flexion/rom_flexion/displacement.csv',delimiter=',',usecols=(0,1,2))
stress=s.analysis.tensor(s.analysis.parse_presol(case/'results/rom_flexion/rom_flexion/solid_s.txt',m))
strain=s.analysis.tensor(s.analysis.parse_presol(case/'results/rom_flexion/rom_flexion/solid_e.txt',m),True)
sc=s.no_cl.read(s.PARAMETERS)['disc_E_scale']
for i,level in enumerate(s.DISCS):
 t=time.monotonic()
 model=disc(m,level,{3:3.,4:1.,5:24.})
 ref=np.load(case/'condensed'/('K34.npy' if i==0 else 'K45.npy'))
 un,eps,sig=fields(model,q)
 ids=model['ids']
 ase=lambda a,b:np.linalg.norm(a-b)/np.linalg.norm(b)
 print(level,time.monotonic()-t,'K',ase(model['K'],ref),'U',ase(un,u[model['nodes']]),'S',ase(sig*sc[i],stress[ids]),'E',ase(eps,strain[ids]),flush=True)

