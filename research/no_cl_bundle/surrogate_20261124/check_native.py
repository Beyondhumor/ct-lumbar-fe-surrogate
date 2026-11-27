"""Cross-check independent FE assembly against new ANSYS field solutions."""
from pathlib import Path
from tempfile import mkdtemp
import json
import pickle
import re

import analyze
import generate as fe
from t10_solver import fields
import numpy as np

S=fe.study
ROOT=fe.HERE
ORIGINAL_MAKE=S.native.make
SELECTED=[("P11","dhi_reference","flexion"),("P22","own_ct","left_bending")]


def run(patient,arm,direction,scratch):
    source=S.STUDY/"cases"/patient/arm
    base=source/"linear_base"
    model=pickle.load((source/"research_model.pkl").open("rb"))
    values,_=analyze.patient_values(patient,False)
    # Perturb the two tissue moduli independently before the native witness run.
    values["AF_E34_mpa"]*=.87
    values["NP_E34_mpa"]*=1.04
    values["AF_E45_mpa"]*=1.06
    values["NP_E45_mpa"]*=.81
    carriers,rm,compression=fe.assembly(model,values)
    rows=S.no_cl.read(source/"condensed/spring_rows.json")["rows"]
    assert len(rows)==len(rm.rows)
    ids={}
    for fresh,original in zip(rm.rows,rows):
        assert fresh["name"]==original["name"]
        assert np.allclose(fresh["b"],original["b"],atol=1e-10)
        assert abs(fresh["gap_mm"]-original["gap_mm"])<1e-10
        assert abs(fresh["k_base"]-original["k_base"])<1e-7
        ids[fresh["eid"]]=original["eid"]
    case=rm.solve(fe.SOLVER_PARAMS,direction,moment_nm=7.5,force=500*compression+7500*fe.MOMENTS[direction])
    assert case["mechanical_equilibrium_checks_passed"]
    case["active_element_ids"]=[ids[eid] for eid in case["active_element_ids"]]
    q=np.asarray(case["q12"])

    def assign(out,params,active_ids):
        info=ORIGINAL_MAKE(out,params,active_ids)
        path=out/"model.inp"
        text=path.read_text(encoding="ascii")
        table={}
        for index,suffix in enumerate(("34","45")):
            for role,young in ((3,values["AF_E"+suffix+"_mpa"]),(4,values["NP_E"+suffix+"_mpa"]),
                              (5,24*fe.FROZEN["disc_E_scale"][index])):
                mid=100+10*index+role
                text,count=re.subn(rf"(?m)^MP,EX,{mid},[^\n]+$",f"MP,EX,{mid},{young:.16g}",text)
                assert count==1
                table[str(mid)]=young
        path.write_text(text,encoding="ascii")
        info["DHI_materials"]=table
        info["linear_model_sha256"]=S.digest(path)
        fe.write(out/"manifest.json",info)
        return info

    S.native.BASE=base
    S.native.CONDENSED=source/"condensed"
    S.native.make=assign
    key="study_"+direction
    result=scratch/key
    S.wait_for_mapdl()
    native=S.native.verify(result,key,fe.SOLVER_PARAMS,case,{"compression_n":500,
                            "moment_nmm":(7500*fe.MOMENTS[direction][3:6]).tolist()})
    folder=result/key
    stress=S.analysis.tensor(S.analysis.parse_presol(folder/"solid_s.txt",model))
    strain=S.analysis.tensor(S.analysis.parse_presol(folder/"solid_e.txt",model),True)
    u=np.loadtxt(folder/"displacement.csv",delimiter=",",usecols=(0,1,2))
    compare={}
    for level,part in zip(fe.DISCS,carriers):
        un,ep,sg=fields(part,q)
        checks={"displacement":(un,u[part["nodes"]]),"strain":(ep,strain[part["ids"]]),
                "stress":(sg,stress[part["ids"]])}
        compare[level]={name:float(np.linalg.norm(a-b)/np.linalg.norm(b)) for name,(a,b) in checks.items()}
        assert max(compare[level].values())<1e-6,compare
    return {"patient":patient,"arm":arm,"load":key,"inputs":values,"field_relative_frobenius_error":compare,
            "native":native,"native_input_sha256":S.digest(result/"model.inp")}


if __name__=="__main__":
    receipt=ROOT/"native_check.json"
    records=S.no_cl.read(receipt)["witnesses"] if receipt.exists() else []
    completed={(r["patient"],r["arm"],r["load"].removeprefix("study_")) for r in records}
    S.linear.CORES=12
    with S.FileLock(str(S.STUDY/"native.lock"),timeout=1800):
        for case in SELECTED:
            if case in completed:
                continue
            folder=Path(mkdtemp(prefix="native_witness_",dir=ROOT.parent/"scratch"))
            records.append(run(*case,folder))
            fe.write(receipt,{"passed":len(records)==len(SELECTED),
                "passed_witnesses":len(records),"planned_witnesses":len(SELECTED),"witnesses":records})
    print([r["field_relative_frobenius_error"] for r in records],flush=True)

