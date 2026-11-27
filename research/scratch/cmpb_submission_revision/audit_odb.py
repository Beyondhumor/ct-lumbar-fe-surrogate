"""Read native logarithmic principal-strain invariants from existing ODBs."""
import os,json
import numpy as np
from odbAccess import openOdb
ROOT=os.path.dirname(os.path.abspath(__file__))
OLD=os.environ.get('LUMBAR_ODB_INPUT',os.path.join(os.path.dirname(ROOT),'r1_r2_ethics13_20261125','nonlinear'))
rows=[]
for case,job in [('P11','P11_nl6'),('P22','P22_nl4'),('P19','P19_nl4'),('P22_coarse','P22_coarse_nl5')]:
    folder=os.path.join(OLD,case)
    path=os.path.join(folder,job+'.odb')
    if not os.path.exists(path):
        rows.append({'case':case,'error':'requested ODB absent','job':job});continue
    with open(os.path.join(folder,'build.json')) as f:build=json.load(f)
    posterior=set(int(a['abaqus_element']) for a in build['af_element_map'] if a['posterior'])
    os.chdir(folder)
    print('Reading '+case);sysstdout=__import__('sys').stdout;sysstdout.flush()
    odb=openOdb(job+'.odb',readOnly=True)
    field=odb.steps[odb.steps.keys()[-1]].frames[-1].fieldOutputs['LE']
    ins=odb.rootAssembly.instances['PART-1-1']
    vals=field.getSubset(region=ins.elementSets['AF']).values
    native=[]; manual=[]; nominal=[]
    for v in vals:
        if int(v.elementLabel) not in posterior:continue
        native.append(float(v.maxPrincipal))
        a=v.data
        mat=np.array([[a[0],a[3],a[4]],[a[3],a[1],a[5]],[a[4],a[5],a[2]]])
        manual.append(float(np.linalg.eigvalsh(mat).max()))
        nominal.append(float(np.expm1(v.maxPrincipal)))
    fibers=field.getSubset(region=ins.elementSets['FIBERS']).values
    fdata=[float(v.data[0]) for v in fibers]
    rows.append(dict(case=case,job=job,
        native_LE_peak_pct=float(max(native)*100),native_LE_p95_pct=float(np.quantile(native,.95)*100),
        nominal_peak_pct=float(max(nominal)*100),old_manual_peak_pct=float(max(manual)*100),
        compressed_fiber_ips=sum(a<0 for a in fdata),fiber_ips=len(fdata)))
    odb.close()
with open(os.path.join(ROOT,'native_odb_audit.json'),'w') as f:json.dump(rows,f,indent=2)
print(json.dumps(rows,indent=2))
