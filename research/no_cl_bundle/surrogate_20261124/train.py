"""Train on finite-element model groups, with validation-only selection and an untouched test split."""
from pathlib import Path
import json
import time
import sys

import generate as fe
import numpy as np
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import Ridge
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import make_pipeline
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
import joblib

ROOT=fe.HERE
KEYS=fe.FEATURES
BOUNDS=np.asarray(fe.BOUNDS)
CASES=fe.DISCS


def scale(x):
    return 2*(x-BOUNDS[:,0])/(BOUNDS[:,1]-BOUNDS[:,0])-1.


def candidates():
    yield "quadratic",make_pipeline(PolynomialFeatures(2),Ridge(alpha=1e-6))
    yield "cubic_ridge",make_pipeline(PolynomialFeatures(3),Ridge(alpha=.002))
    for g in (.10,.27,.65,1.4):
        for a in (1e-5, 1e-3):
            yield f"rbf_{g}_{a}",KernelRidge(kernel="rbf",gamma=g,alpha=a)
    for length in (.8,1.6,3.2):
        kernel=ConstantKernel(1.,constant_value_bounds="fixed")*Matern(
            length_scale=length,length_scale_bounds="fixed",nu=2.5)
        yield f"matern_{length}",GaussianProcessRegressor(kernel=kernel,alpha=1e-6,optimizer=None)


def evaluation(y,p,heads,criteria):
    out={}
    for i,name in enumerate(heads):
        err=p[:,i]-y[:,i]
        threshold=criteria[name.rsplit("/",1)[1]]
        mae=float(np.mean(np.abs(err)))
        p95=float(np.quantile(np.abs(err),.95))
        sd=np.linalg.norm(y[:,i]-y[:,i].mean())
        out[name]={"n":len(err),"MAE":mae,"P95_absolute":p95,"max_absolute":float(np.max(np.abs(err))),
                   "RMSE":float(np.sqrt(np.mean(err*err))),"bias":float(np.mean(err)),
                   "R2":float(1-np.linalg.norm(err)**2/sd**2) if sd>1e-12 else None,
                   "MAE_limit":threshold["MAE_le"],"P95_limit":threshold["P95_abs_le"],
                   "passes":mae<=threshold["MAE_le"] and p95<=threshold["P95_abs_le"]}
    return out


def train():
    design=fe.plan()
    groups={split:[] for split in ("train","validation","test")}
    missing=[]
    rejected=[]
    for e in design["entries"]:
        file=ROOT/"labels"/(e["id"]+".json")
        if not file.exists():
            missing.append(e["id"])
            continue
        row=fe.study.no_cl.read(file)
        if row["status"]!="ok":
            rejected.append({"id":e["id"],"reason":row["error"]})
        else:
            groups[row["split"]].append(row)
    if missing:
        raise RuntimeError(f"{len(missing)} uncomputed label groups")
    for key,value in groups.items():
        assert len(value) >= (70 if key=="train" else 20), (key,len(value))
    heads=sorted(groups["train"][0]["outputs"])
    def arrays(key):
        return (scale(np.array([[r["inputs"][key] for key in KEYS] for r in groups[key]])),
                np.array([[r["outputs"][k] for k in heads] for r in groups[key]]))
    x,y=arrays("train")
    xv,yv=arrays("validation")
    models={}
    selection=[]
    for name, model in candidates():
        model.fit(x,y)
        pv=model.predict(xv)
        selection.append((name,np.sqrt(np.mean((pv-yv)**2,axis=0))))
        models[name]=model
    winner=np.argmin(np.array([v for _,v in selection]),axis=0)
    selected=[selection[i][0] for i in winner]
    kept=set(selected)
    bundle={"version":"no_CL_20261124_solution_surrogate","features":KEYS,"bounds":BOUNDS,"heads":heads,
            "models":{name:models[name] for name in kept},"selection":selected}
    temp=ROOT/"surrogate_model.tmp"
    joblib.dump(bundle,temp,compress=3)
    temp.replace(ROOT/"surrogate_model.joblib")
    # Test labels are only evaluated after validation-based model selection is frozen.
    xt,yt=arrays("test")
    pred=raw_predict(bundle,xt)
    stats=evaluation(yt,pred,heads,design["engineering_accuracy"])
    by_metric={}
    for key,(label,unit,_) in fe.METRICS.items():
        heads_for_metric=[(name,v) for name,v in stats.items() if name.endswith("/"+key)]
        by_metric[key]={"label":label,"unit":unit,"heads":len(heads_for_metric),
                        "passing_heads":sum(v["passes"] for _,v in heads_for_metric),
                        "worst_head_MAE":max(v["MAE"] for _,v in heads_for_metric),
                        "worst_head_P95":max(v["P95_absolute"] for _,v in heads_for_metric)}
    splits={key:[r["id"] for r in values] for key,values in groups.items()}
    fe.write(ROOT/"accuracy.json",{"splits":splits,"rejected_groups":rejected,
        "model_sha256":fe.study.digest(ROOT/"surrogate_model.joblib"),"selected_model_by_output":dict(zip(heads,selected)),
        "native_numerical_equivalence_status":"see native_check.json",
        "no_test_used_in_fit_or_selection":True,
        "by_metric":by_metric,"held_out_test":stats,
        "all_project_heads_pass":all(value["passes"] for name,value in stats.items()
         if not name.endswith(("/np_mean_compression_mpa","/facet_compression_n")))})
    print({key:len(v) for key,v in splits.items()},by_metric,flush=True)


def raw_predict(bundle,x):
    y=np.empty((len(x),len(bundle["heads"])))
    for name,model in bundle["models"].items():
        columns=[i for i,method in enumerate(bundle["selection"]) if method==name]
        y[:,columns]=model.predict(x)[:,columns]
    columns={name:index for index,name in enumerate(bundle["heads"])}
    for name,index in columns.items():
        metric=name.rsplit("/",1)[1]
        if metric in ("ROM_deg","posterior_bulge_mm","af_posterior_peak_vm_mpa",
                      "np_peak_vm_mpa","facet_compression_n"):
            y[:,index]=np.maximum(y[:,index],0.)
    for level in fe.DISCS:
        for protocol in ("rom","study"):
            first=y[:,columns[f"{level}/{protocol}_flexion/ROM_deg"]]
            last=y[:,columns[f"{level}/{protocol}_extension/ROM_deg"]]
            y[:,columns[f"{level}/{protocol}_summary/sROM_deg"]]=first+last
        for metric in fe.METRICS:
            if metric in ("sROM_deg","ROM_deg"):
                continue
            inputs=[columns[f"{level}/{case}/{metric}"] for case in fe.LOADS if case.startswith("study_")]
            y[:,columns[f"{level}/study_summary/{metric}"]]=y[:,inputs].max(axis=1)
    return y


def inputs_from_request(request):
    if "inputs" in request:
        values=request["inputs"]
    else:
        values={}
        for suffix,level in zip(("34","45"),CASES):
            disc = request[level]
            values["DHI_ratio"+suffix]=fe.study.geom.dhi({k:disc[k] for k in ("a","c","n","o")})/fe.study.geom.dhi(fe.study.geom.BASE_MEASURE[level])
            values[f"AF_E{suffix}_mpa"]=float(disc["AF_E_mpa"])
            values[f"NP_E{suffix}_mpa"]=float(disc["NP_E_mpa"])
    x=np.asarray([float(values[key]) for key in KEYS])
    out=[KEYS[i] for i in range(len(x)) if not np.isfinite(x[i]) or x[i]<BOUNDS[i,0] or x[i]>BOUNDS[i,1]]
    if out:
        raise ValueError("Inputs outside sampled domain: "+", ".join(out))
    return x


def predict(bundle,request):
    return dict(zip(bundle["heads"],raw_predict(bundle,scale(inputs_from_request(request)[None,:]))[0].tolist()))


if __name__=="__main__":
    if len(sys.argv)>1:
        receipt=fe.study.no_cl.read(ROOT/"accuracy.json")
        native=fe.study.no_cl.read(ROOT/"native_check.json")
        if not receipt["all_project_heads_pass"] or not native["passed"]:
            raise RuntimeError("Model-equivalence evidence is incomplete")
        if fe.study.digest(ROOT/"surrogate_model.joblib")!=receipt["model_sha256"]:
            raise RuntimeError("Model file failed integrity check")
        bundle=joblib.load(ROOT/"surrogate_model.joblib")
        request=fe.study.no_cl.read(Path(sys.argv[1]))
        print(json.dumps(predict(bundle,request),ensure_ascii=False,indent=2))
    else:
        train()

