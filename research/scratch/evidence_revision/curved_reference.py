from pathlib import Path
from copy import deepcopy
import sys,json,pickle,os,hashlib,time
os.environ["OMP_NUM_THREADS"]="1";os.environ["OPENBLAS_NUM_THREADS"]="1"
import numpy as np
W=Path('external_data/医学影像-力学项目攻坚')
R=Path(__file__).resolve().parent
sys.path.insert(0,str(W/"病例适配参数化建模"))
import parameterized as pb
ROOT=pb.BUNDLE/"paired_CT13_20261118/cases"
CASES={**pb.load_json(W/"病例适配参数化建模/validation_14.json")["cases"],**pb.load_json(W/"病例适配参数化建模/validation_extra.json")["cases"]}
ATLAS=None
def reference(case):
 with (ROOT/case/"own_ct/research_model.pkl").open("rb") as f:own=pickle.load(f)
 source=Path(own["geometry_report"]["source"])/"anatomy.json"
 if not source.is_file():
  alternate=Path('external_data/cases')/("case"+case[1:])/"mesh/anatomy.json"
  if not alternate.is_file() or hashlib.sha256(alternate.read_bytes()).hexdigest()!=own["geometry_report"]["source_anatomy_sha256"]:
   raise FileNotFoundError(str(source))
  source=alternate
 raw=pb.load_json(source)
 m=deepcopy(own)
 if "quadratic_cells" in m:
  cut=int(np.min(m["quadratic_cells"][:,4:]))
  m["points"]=m["points"][:cut]
  for body in m["rigid_bodies"]:
   body["nodes"]=np.asarray(body["nodes"])[np.asarray(body["nodes"])<cut]
  del m["quadratic_cells"]
 m["anatomy"]["discs"]=deepcopy(raw["discs"])
 m=pb.study.geom.remesh(m,24)
 m=pb.study.geom.calibrate_level(m,1.)
 m=pb.study.quad.elevate(m)
 m["geometry_report"]["curved_reference"]={"source_sha256":hashlib.sha256(source.read_bytes()).hexdigest(),
  "endplates":"original archived CT-derived thin-plate spline fields, no replacement by planes",
  "unchanged":"case-specific rigid-bone assembly, ligament anchors, facets, material priors and loading"}
 return m
def models(case):
 global ATLAS
 if ATLAS is None:ATLAS=pb.study.geom.seed(pb.BUNDLE,24)
 own=reference(case)
 profile=pb.extract(own)
 param=pb.make_model(profile,ATLAS)
 return own,param,profile
def geometry(a,b):
 out={}
 for level in pb.DISC_LEVELS:
  arr=[]
  for m in (a,b):
   comp=next(c for c in m["components"] if c["name"]==level)
   ids=np.flatnonzero(np.all((m["cells"]>=comp["node_offset"])&(m["cells"]<comp["node_offset"]+comp["node_count"]),axis=1))
   p=m["points"][np.unique(m["quadratic_cells"][ids])]+m["ras_origin_mm"]
   d=next(d for d in m["anatomy"]["discs"] if d["name"]==level)
   arr.append(p-np.r_[d["center_xy"],(p[:,2].min()+p[:,2].max())/2])
  delta=arr[1]-arr[0]
  out[level]={"centered_node_RMS_mm":float(np.sqrt(np.mean(np.sum(delta**2,axis=1)))),
     "centered_node_max_mm":float(np.linalg.norm(delta,axis=1).max()),
     "reference_span_mm":np.ptp(arr[0],axis=0).tolist(),"parameterized_span_mm":np.ptp(arr[1],axis=0).tolist()}
 return out
def run(case):
 path=R/"cases"/(case+".json");path.parent.mkdir(exist_ok=True)
 if path.exists():return pb.load_json(path)
 try:
  t=time.perf_counter();a,b,profile=models(case)
  checks=[pb.study.quad.jacobian_check(m,np.zeros_like(m["points"])) for m in (a,b)]
  if not all(c["passed"] for c in checks):raise ValueError("Quadratic Jacobian gate failed")
  y1=pb.fe.fe(CASES[case]["inputs"],a);y2=pb.fe.fe(CASES[case]["inputs"],b)
  data={"case":case,"status":"ok","reference":y1,"parametric":y2,"geometry":geometry(a,b),
     "landmarks":profile,"inputs":CASES[case]["inputs"],"jacobian_passed":True,"elapsed_s":time.perf_counter()-t,
     "provenance":a["geometry_report"]["curved_reference"]}
 except Exception as e:
  data={"case":case,"status":"failed","error":repr(e)}
 path.write_text(json.dumps(data,indent=2,allow_nan=False),encoding="utf-8")
 print(case,data["status"],data.get("geometry",data.get("error")),flush=True)
 return data
if __name__=="__main__":
 selected=sorted(CASES) if "--all" in sys.argv else sys.argv[1:] or ["P11","P22","P20"]
 from concurrent.futures import ProcessPoolExecutor
 with ProcessPoolExecutor(max_workers=4) as pool:rows=list(pool.map(run,selected))
 (R/"curved_cases.json").write_text(json.dumps(rows,indent=2),encoding="utf-8")

