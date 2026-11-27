"""Compare same-load paired CT/template cases and recompute finite-element sensitivities."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import pickle
import sys
import statistics

import generate as fe
import train
import joblib
import numpy as np

ROOT=fe.HERE
STUDY=fe.study
COHORT=ROOT.parent/"paired_CT13_20261118"


def patient_values(patient, inverse=False):
    measurements=STUDY.no_cl.read(COHORT/"cases"/patient/"input.json")["measurements"]
    values={}
    for i,(suffix,level) in enumerate(zip(("34","45"),fe.DISCS)):
        ratio=STUDY.geom.dhi(measurements[level])/STUDY.geom.dhi(STUDY.geom.BASE_MEASURE[level])
        values["DHI_ratio"+suffix]=ratio
        scale=fe.FROZEN["disc_E_scale"][i]/(ratio if inverse else 1)
        values[f"AF_E{suffix}_mpa"]=3*scale
        values[f"NP_E{suffix}_mpa"]=scale
    return values,measurements


def patient_task(task):
    patient,arm,variant=task
    values,_=patient_values(patient,variant=="inverse")
    folder=COHORT/"cases"/patient/arm
    with (folder/"research_model.pkl").open("rb") as stream:
        model=pickle.load(stream)
    y=fe.fe(values,model)
    if variant=="fixed":
        for d in fe.DIRECTIONS:
            native=STUDY.no_cl.read(folder/"results"/f"rom_{d}"/"verified_result.json")
            for level in fe.DISCS:
                assert abs(y[f"{level}/rom_{d}/ROM_deg"]-native["ROM"][level]["ROM_deg"])<1e-6,(patient,arm,d,level)
    return patient,arm,variant,y


def sensitivity_task(task):
    key,values=task
    return key,fe.fe(values)


def compare():
    prior=STUDY.no_cl.read(COHORT/"physical_metrics_comparison.json")["patients"]
    tasks=[(p,a,v) for v in ("fixed","inverse") for p in prior for a in STUDY.ARMS]
    with ProcessPoolExecutor(max_workers=6) as pool:
        result={}
        for patient,arm,variant,y in pool.map(patient_task,tasks):
            result.setdefault(variant,{}).setdefault(patient,{})[arm]=y
            print("patient",variant,patient,arm,flush=True)
    def stats_for(variant):
        rows=result[variant]
        heads=sorted(rows[prior[0]]["own_ct"])
        p=np.array([[rows[k]["dhi_reference"][h] for h in heads] for k in prior])
        y=np.array([[rows[k]["own_ct"][h] for h in heads] for k in prior])
        errors=train.evaluation(y,p,heads,fe.plan()["engineering_accuracy"])
        return {name:{k:v for k,v in row.items() if k not in ("MAE_limit","P95_limit","passes")} for name,row in errors.items()}
    product={"patients":prior,"cohort_in_surrogate_training":False,
             "native_pure_moment_ROM_crosscheck_all_fixed_cases":True,
             "original_fixed_and_inverse_arms_matched_materials":True,
             "loads":fe.LOADS,"absolute_difference_by_head":{v:stats_for(v) for v in result},
             "labelled_fields":result}
    fe.write(ROOT/"patient_comparison.json",product)


def sensitivity():
    cases=("P11","P06","P22")
    jobs=[]
    for patient in cases:
        base, _ = patient_values(patient,False)
        for key in fe.FEATURES:
            for sign in (-1,1):
                new = {**base,key:base[key]*(1+sign*.01)}
                jobs.append(((patient,key,sign),new))
    with ProcessPoolExecutor(max_workers=6,initializer=fe.init) as pool:
        result=dict(pool.map(sensitivity_task,jobs))
    per_patient={}
    for patient in cases:
        base,measurements=patient_values(patient,False)
        dd={}
        for key in fe.FEATURES:
            u,v=result[patient,key,1],result[patient,key,-1]
            dd[key]={head:(u[head]-v[head])/2 for head in u}
        raw={}
        for suffix,level in zip(("34","45"),fe.DISCS):
            a,c,n,o=(measurements[level][key] for key in ("a","c","n","o"))
            for key,weight in zip(("a","c","n","o"),(a/(a+c),c/(a+c),-n/(n+o),-o/(n+o))):
                raw[level+"/"+key]={head:weight*d for head,d in dd["DHI_ratio"+suffix].items()}
        per_patient[patient]={"measurements_mm":measurements,"inputs":base,
                              "response_per_1pct":{**raw,**dd}}
    # Equal weight to the three preselected geometry anchors, no clinical pooling.
    keys=[key for key in per_patient[cases[0]]["response_per_1pct"] if not key.startswith("DHI_ratio")]
    heads=per_patient[cases[0]]["response_per_1pct"][keys[0]]
    summary={head:sorted(((key,statistics.mean(abs(per_patient[p]["response_per_1pct"][key][head])
                                     for p in cases)) for key in keys),key=lambda item:-item[1]) for head in heads}
    fe.write(ROOT/"sensitivity.json",{"cases":list(cases),"step_percent":1.,
           "geometry":"DHI ratio transport, fixed wedge and footprints. Separate raw DHI-component effects use the chain rule.",
           "response_definition":"Absolute and signed response in the output units per 1% fractional input change. Moduli independent.",
           "finite_elements_used":True,"patient_outcomes_used":False,"by_case":per_patient,
           "mean_absolute_response_rank_by_output":summary})


def proxy_external():
    doc=STUDY.no_cl.read(ROOT/"patient_comparison.json")
    bundle=joblib.load(ROOT/"surrogate_model.joblib")
    heads=bundle["heads"]
    outputs={}
    rejected=[]
    for patient in doc["patients"]:
        vals,_=patient_values(patient,False)
        try:
            proxy=train.predict(bundle,{"inputs":vals})
        except ValueError as exc:
            rejected.append({"patient":patient,"reason":str(exc)})
            continue
        observations=doc["labelled_fields"]["fixed"][patient]
        outputs[patient]={"surrogate":proxy,"parametric_FE":observations["dhi_reference"],
                          "own_CT_FE":observations["own_ct"]}
    p=np.array([[r["surrogate"][h] for h in heads] for r in outputs.values()])
    summary={}
    for arm in ("parametric_FE","own_CT_FE"):
        y=np.array([[r[arm][h] for h in heads] for r in outputs.values()])
        summary[arm]=train.evaluation(y,p,heads,fe.plan()["engineering_accuracy"])
    fe.write(ROOT/"external_surrogate.json",{"patients_evaluated":list(outputs),"out_of_domain":rejected,
              "neither_fit_nor_model_selection_used_CT_cases":True,"statistics":summary,"predictions":outputs})


if __name__=="__main__":
    mode=sys.argv[1]
    {"compare":compare,"sensitivity":sensitivity,"external":proxy_external}[mode]()

