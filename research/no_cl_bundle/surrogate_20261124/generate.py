"""Generate compact, independently assembled no-CL finite-element labels."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from types import ModuleType
from tempfile import TemporaryDirectory
import argparse
import json
import os
import pickle
import shutil
import sys
import traceback

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
HERE = Path(__file__).resolve().parent
BUNDLE = HERE.parent
sys.path.insert(0, str(BUNDLE / "paired_CT13_20261118"))
import paired_study as study
import numpy as np
from scipy.stats import qmc
from t10_solver import disc, fields

DISCS = study.DISCS
FROZEN = study.no_cl.read(study.PARAMETERS)
MOMENTS = {d: np.r_[np.zeros(3), np.asarray(study.analysis.MOMENTS[d]), np.zeros(6)]
           for d in study.analysis.LABEL}
DIRECTIONS = tuple(d for d in MOMENTS if d != "standing")
LOADS = {**{f"rom_{d}": (d, 0., 10.) for d in DIRECTIONS},
         **{f"study_{d}": (d, 500., (0. if d=="standing" else 7.5)) for d in MOMENTS}}
FEATURES = ("DHI_ratio34","DHI_ratio45","AF_E34_mpa","AF_E45_mpa","NP_E34_mpa","NP_E45_mpa")
BOUNDS = ((.9,1.44),(.9,1.44),(1.65,3.20),(1.45,2.70),(.55,1.06),(.48,.90))
METRICS = {
    "af_posterior_peak_vm_mpa": ("后方纤维环峰值 von Mises 应力","MPa",.20),
    "np_peak_vm_mpa": ("髓核峰值 von Mises 应力","MPa",.10),
    "posterior_bulge_mm": ("椎间盘后方最大膨出","mm",.15),
    "af_posterior_peak_principal_pct": ("后方纤维环最大主应变","百分点",4.),
    "ROM_deg": ("节段 ROM","°",.5),
    "sROM_deg": ("前屈与后伸 ROM 之和","°",.8),
    "np_mean_compression_mpa": ("髓核平均压缩应力","MPa",.04),
    "facet_compression_n": ("小关节等效压缩力合计","N",20.),
}
SOLVER_PARAMS = {**FROZEN,"disc_E_scale":[1.,1.]}
SEED = None


def init():
    global SEED
    SEED = study.geom.seed(BUNDLE,24)


def write(path, obj):
    study.write(path,obj)


def plan():
    labels = HERE / "labels"
    labels.mkdir(exist_ok=True)
    file = HERE / "design.json"
    if file.exists():
        return study.no_cl.read(file)
    entries = []
    for split, seed, exponent in (("train",36271,7),("validation",48603,5),("test",18293,5)):
        uv = qmc.Sobol(len(FEATURES),scramble=True,seed=seed).random_base2(exponent)
        values = qmc.scale(uv,*np.asarray(BOUNDS).T)
        entries.extend({"id":f"{split}_{i+1:03d}","split":split,"inputs":dict(zip(FEATURES,row))}
                       for i,row in enumerate(values.tolist()))
    definition = {
        "proposal":None,
        "entries":entries, "feature_bounds":dict(zip(FEATURES,BOUNDS)),
        "tissue_moduli_are_independent_inputs":True,
        "proposal_np_maximum_stress_operationalization":"maximum nucleus von Mises",
        "project_cases":"500 N axial compression + 7.5 N m where applicable; both lateral directions implemented; no prescribed angle",
        "lateral_moment_assumption_nm":7.5,
        "separate_ROM_protocol":"10 N m pure moment, four directions",
        "dhi_formula":"(a+c)/(n+o); geometry only uses relative DHI; all four reported sensitivities use the chain rule",
        "QC_scope":"small-displacement T10 FE agreement, no clinical prediction",
        "engineering_accuracy": {key: {"label":v[0], "unit":v[1],"MAE_le":v[2],"P95_abs_le":2*v[2]}
                                  for key,v in METRICS.items()},
        "engineering_tolerances_analyst_selected_before_first_fit":True,
        "training_excludes_legacy_200_and_real_patient_outcomes":True,
    }
    write(file, definition)
    return definition


def geom_inputs(values):
    ratios = [values["DHI_ratio34"], values["DHI_ratio45"]]
    return study.no_cl.measurements_from_ratios(study.geom.BASE_MEASURE, ratios)


def new_model(values):
    global SEED
    if SEED is None:
        init()
    model = study.geom.morph(SEED, geom_inputs(values), 24)
    return study.normalize(model, SEED)


def spring_geometry(model):
    """Mirror the strictly linear native carrier's actual anchors and tributary facets."""
    x = model["points"]
    pilots = {b["name"]: b["pilot_node"] for b in model["rigid_bodies"]}
    owner = {int(n): b["name"] for b in model["rigid_bodies"] for n in b["nodes"]}
    rows = []

    def add(name, positions, hosts, k, gap, kind, area=None):
        delta = positions[1]-positions[0]
        direction = delta/np.linalg.norm(delta)
        coefficients = np.zeros(12)
        for pos, host, sign in zip(positions, hosts, (-1., 1.)):
            if host == "L5":
                continue
            at = 0 if host=="L3" else 6
            coefficients[at:at+3] = sign*direction
            coefficients[at+3:at+6] = sign*np.cross(pos-x[pilots[host]],direction)
        rows.append({"eid":len(rows)+1,"name":name,"kind":kind,
                     "family":name.split("_")[2] if kind=="ligament" else "facet",
                     "disc":"_".join(name.split("_")[:2]),
                     "b":coefficients.tolist(),"k_base":float(k),"gap_mm":float(gap),
                     "area_mm2":area})

    for link in model["links"]:
        p, q = link["nodes"]
        segment = x[[p,q]]
        stiffness = link.get("generalized_stiffness_n_per_mm")
        if stiffness is None:
            stiffness = link["young_mpa"]*link["area_mm2"]/np.linalg.norm(segment[1]-segment[0])
        add(link["name"], segment, [owner[p],owner[q]], stiffness, 0., "ligament")
    for c in model["contacts"]:
        upper, lower = c["name"].split("_")[:2]
        master = x[np.unique(c["master_faces"])]
        center = master.mean(0)
        normal = np.linalg.svd(master-center,full_matrices=False)[2][-1]
        triangles = x[np.asarray(c["slave_faces"],int)]
        n = np.cross(triangles[:,1]-triangles[:,0],triangles[:,2]-triangles[:,0])
        normal *= 1 if n[0]@normal > 0 else -1
        areas = np.linalg.norm(n,axis=1)*.5
        a = triangles.mean(1)
        gaps = (center-a)@normal
        if np.min(gaps)<=1e-6:
            raise ValueError(f"{c['name']}: invalid neutral facet gap {float(np.min(gaps)):.5f} mm")
        for point, gap, area in zip(a,gaps,areas):
            add(c["name"],[point,point+gap*normal],[lower,upper],
                c["normal_stiffness_mpa_per_mm"]*area,gap,"facet",float(area))
    return rows


def assembly(model, values):
    carriers = []
    for i,(suffix,level) in enumerate(zip(("34","45"),DISCS)):
        e = {3:values[f"AF_E{suffix}_mpa"],4:values[f"NP_E{suffix}_mpa"],
             5:24*FROZEN["disc_E_scale"][i]}
        carriers.append(disc(model,level,e))
    rows = spring_geometry(model)
    with TemporaryDirectory(prefix="T10_",dir=study.no_cl.ROOT/"scratch") as temp:
        temp = Path(temp)
        for key,carrier in zip(("K34","K45"),carriers):
            np.save(temp/(key+".npy"),carrier["K"])
        (temp/"spring_rows.json").write_text(json.dumps({"rows":rows}),encoding="utf-8")
        reduced = study.reduced.ReducedModel(temp)
    x = model["points"]
    triangles = x[np.asarray(model["load_faces"])]
    area = np.linalg.norm(np.cross(triangles[:,1]-triangles[:,0],triangles[:,2]-triangles[:,0]),axis=1)*.5
    center = np.average(triangles.mean(1),axis=0,weights=area)
    pilot = next(body["pilot_node"] for body in model["rigid_bodies"] if body["name"]=="L3")
    compression = np.r_[0.,0.,-1.,np.cross(center-x[pilot],np.array([0.,0.,-1.])),np.zeros(6)]
    return carriers,reduced,compression


def vm(stress):
    dev=stress-np.trace(stress,axis1=-2,axis2=-1)[...,None,None]*np.eye(3)/3
    return np.sqrt(1.5*np.sum(dev*dev,axis=(-1,-2)))


def output_rows(model, carriers, rm, compression):
    anatomy = {d["name"]:d for d in model["anatomy"]["discs"]}
    coords = model["points"]
    roles = model["tissue_roles"]
    E6 = np.empty((len(roles),4,6))
    S6 = np.empty_like(E6)
    displacement = np.zeros_like(coords)
    def components(tensor,engineering=False):
        t=np.stack([tensor[...,0,0],tensor[...,1,1],tensor[...,2,2],
                    tensor[...,0,1],tensor[...,1,2],tensor[...,0,2]],axis=-1)
        if engineering:
            t[...,3:] *= 2
        return t
    states={}
    for key,(direction,force,moment) in LOADS.items():
        d = direction if direction != "standing" else "extension"
        result=rm.solve(SOLVER_PARAMS,d,moment_nm=moment,force=force*compression+1000*moment*MOMENTS[direction])
        assert result["mechanical_equilibrium_checks_passed"]
        q=np.asarray(result["q12"])
        # Non-solid rigid nodes (including fit markers) carry their exact pilot motion.
        for p,body in enumerate(model["rigid_bodies"]):
            ns=body["nodes"]
            b=q[6*p:6*p+6] if p<2 else np.zeros(6)
            displacement[ns]=b[:3]+np.cross(b[3:],coords[ns]-coords[body["pilot_node"]])
        result_values={}
        for level,carrier in zip(DISCS,carriers):
            u,eps,sig=fields(carrier,q)
            displacement[carrier["nodes"]]=u
            part=carrier["ids"]
            E6[part]=components(eps,True)
            S6[part]=components(sig)
            np_mask=carrier["role"]==4
            result_values[level]={"np_peak_vm_mpa":float(vm(sig[np_mask]).max()),
                                  "ROM_deg":result["ROM_deg"][level] if direction!="standing" else 0.,
                                  "facet_compression_n":sum(row["resisting_force_magnitude_n"] for row in result["spring_states"]
                                                            if row["kind"]=="facet" and row["disc"]==level)}
        reused=study.analysis.outcomes(model,displacement,None,save_native_fields=False,field_components=(S6,E6))
        for level in DISCS:
            row=reused[level]
            result_values[level].update(
                af_posterior_peak_vm_mpa=row["posterior_AF_peak_von_mises_mpa"],
                posterior_bulge_mm=row["posterior_nonaffine_bulge_mm"],
                af_posterior_peak_principal_pct=row["posterior_AF_max_principal_elastic_strain_percent"],
                np_mean_compression_mpa=row["NP_reference_volume_weighted_mean_hydrostatic_compression_mpa"])
        states[key]=result_values
    return states


def flatten(states):
    y={}
    for level in DISCS:
        for condition, vals in states.items():
            if condition.startswith("rom_"):
                y[f"{level}/{condition}/ROM_deg"]=vals[level]["ROM_deg"]
            else:
                for metric, value in vals[level].items():
                    if metric!="ROM_deg" or condition!="study_standing":
                        y[f"{level}/{condition}/{metric}"]=value
        for protocol in ("rom","study"):
            y[f"{level}/{protocol}_summary/sROM_deg"]=sum(states[f"{protocol}_{d}"][level]["ROM_deg"] for d in ("flexion","extension"))
        for metric in METRICS:
            if metric not in ("sROM_deg","ROM_deg"):
                y[f"{level}/study_summary/{metric}"]=max(states[key][level][metric] for key in states if key.startswith("study_"))
    return y


def fe(values, model=None):
    model = new_model(values) if model is None else model
    state=output_rows(model,*assembly(model,values))
    y=flatten(state)
    if not np.isfinite(list(y.values())).all():
        raise ValueError("Nonfinite output")
    return y


def run(entry):
    path = HERE / "labels" / (entry["id"]+".json")
    if path.is_file():
        return entry["id"], study.no_cl.read(path).get("status")
    try:
        result=fe(entry["inputs"])
        write(path,{**entry,"status":"ok","outputs":result})
        return entry["id"],"ok"
    except Exception as e:
        write(path,{**entry,"status":"failed","error":repr(e),"traceback":traceback.format_exc()})
        return entry["id"],"failed: "+repr(e)


def main():
    cli=argparse.ArgumentParser()
    cli.add_argument("--limit",type=int)
    cli.add_argument("--workers",type=int,default=6)
    args=cli.parse_args()
    entries=plan()["entries"]
    if args.limit is not None:
        entries=entries[:args.limit]
    with ProcessPoolExecutor(max_workers=args.workers,initializer=init) as pool:
        for key,status in pool.map(run,entries):
            print(key,status,flush=True)


if __name__=="__main__":
    main()

